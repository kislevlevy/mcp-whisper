import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Event

import pytest

from mcp_whisper import jobs as module
from mcp_whisper import server
from mcp_whisper.transcriber import TranscriptResult, TranscriptSegment

URL = 'https://www.youtube.com/watch?v=abcdefghijk'
OTHER = 'https://youtu.be/12345678901'


@pytest.fixture
def harness(monkeypatch, tmp_path):
    entered, release = Event(), Event()
    calls, cleaned = [], []
    audio = tmp_path / 'audio.mp3'
    audio.write_text('fake')
    monkeypatch.setattr(module, 'detect_video_language', lambda url: 'en')
    monkeypatch.setattr(module, 'download_audio', lambda url: audio)
    monkeypatch.setattr(module, 'cleanup_audio', cleaned.append)

    def transcribe(path, language, progress_callback):
        calls.append((path, language))
        progress_callback(43.0)
        entered.set()
        assert release.wait(5), 'test did not release the worker'
        return TranscriptResult(
            segments=[TranscriptSegment(0, 2, 'Hello.')],
            single_line_text='Hello.', sentence_lines_text='[00:00:00] Hello.',
            language=language, duration=2, engine_used='fake', model_used='fake',
        )

    monkeypatch.setattr(module, 'transcribe', transcribe)
    manager = module.JobManager(max_active=2)
    monkeypatch.setattr(server, 'jobs', manager)
    yield manager, entered, release, calls, cleaned
    release.set()
    manager.close()
    if manager._worker:
        manager._worker.join(5)
        assert not manager._worker.is_alive()


def test_immediate_response_deduplication_and_single_worker(harness):
    manager, entered, release, calls, _ = harness
    first = manager.start(URL)
    assert entered.wait(2)
    with ThreadPoolExecutor(max_workers=12) as pool:
        copies = list(pool.map(lambda _: manager.start('https://youtu.be/abcdefghijk?t=20'), range(24)))
    assert {job.job_id for job in copies} == {first.job_id}
    assert manager.get(first.job_id).progress == 43
    second = manager.start(OTHER)
    assert second.status == 'queued'
    assert len(calls) == 1
    with pytest.raises(ValueError, match='queue is full'):
        manager.start('https://youtu.be/ZYXWVUTSRQP')
    release.set()
    manager._queue.join()
    assert len(calls) == 2
    assert manager.get(first.job_id).status == 'completed'
    assert manager.get(second.job_id).status == 'completed'


def test_tools_cache_all_formats_and_legacy_alias(harness):
    manager, entered, release, calls, cleaned = harness
    first = asyncio.run(server.transcribe_video(URL, return_option='1'))
    assert first.status in ('queued', 'running')
    assert first.poll_after_seconds == 15
    assert entered.wait(2)
    release.set()
    manager._queue.join()
    cached = asyncio.run(server.start_transcription(URL, return_option='all'))
    assert cached.job_id == first.job_id
    assert cached.status == 'completed'
    assert cached.progress == 100
    assert cached.poll_after_seconds is None
    assert cached.result.option_1_single_line == 'Hello.'
    assert cached.result.option_2_sentences == '[00:00:00] Hello.'
    assert cached.result.option_3_segments[0].end == 2
    assert cached.result.language_source == 'youtube_metadata'
    for option, field in [('single_line', 'option_1_single_line'), ('sentences', 'option_2_sentences'), ('segments', 'option_3_segments')]:
        polled = asyncio.run(server.get_transcription(first.job_id, option))
        assert getattr(polled.result, field)
    assert len(calls) == len(cleaned) == 1


def test_failure_is_reported_and_can_be_retried(harness, monkeypatch):
    manager, _, release, _, cleaned = harness
    def fail(*args, **kwargs):
        raise RuntimeError('inference failed')
    monkeypatch.setattr(module, 'transcribe', fail)
    first = manager.start(URL)
    manager._queue.join()
    failed = asyncio.run(server.get_transcription(first.job_id))
    assert failed.status == 'failed'
    assert failed.error == 'inference failed'
    assert failed.result is None
    assert len(cleaned) == 1
    assert manager.start(URL).job_id == first.job_id
    retry = manager.start(URL, retry_failed=True)
    assert retry.job_id != first.job_id
    manager._queue.join()
    # A failure must not terminate the worker or block later jobs.
    other = manager.start(OTHER)
    manager._queue.join()
    assert manager.get(other.job_id).status == 'failed'


def test_metadata_failure_falls_back(harness, monkeypatch):
    manager, entered, release, calls, _ = harness
    def fail(url):
        raise OSError('metadata unavailable')
    monkeypatch.setattr(module, 'detect_video_language', fail)
    first = manager.start(URL)
    assert entered.wait(2)
    release.set()
    manager._queue.join()
    assert calls[0][1] is None
    assert manager.get(first.job_id).language_source == 'whisper_detected'
    assert manager.get(first.job_id).status == 'completed'


def test_language_and_model_are_part_of_key(harness, monkeypatch):
    manager, _, release, calls, _ = harness
    release.set()
    first = manager.start(URL, 'hebrew')
    manager._queue.join()
    assert manager.start(URL, 'iw').job_id == first.job_id
    english = manager.start(URL, 'en')
    manager._queue.join()
    assert english.job_id != first.job_id
    monkeypatch.setattr(module, 'settings', replace(module.settings, fw_default_model='small'))
    changed = manager.start(URL, 'en')
    manager._queue.join()
    assert changed.job_id != english.job_id
    assert [lang for _, lang in calls] == ['he', 'en', 'en']


def test_cache_eviction_and_expiry(harness, monkeypatch):
    manager, _, release, _, _ = harness
    manager.max_cached = 1
    release.set()
    first = manager.start(URL)
    manager._queue.join()
    second = manager.start(OTHER)
    manager._queue.join()
    with pytest.raises(ValueError, match='expired'):
        manager.get(first.job_id)
    assert manager.get(second.job_id).status == 'completed'
    now = module.time.monotonic()
    monkeypatch.setattr(module.time, 'monotonic', lambda: now + 86401)
    with pytest.raises(ValueError, match='expired'):
        manager.get(second.job_id)
    assert manager.start(OTHER).job_id != second.job_id


def test_invalid_input_does_not_enqueue(harness):
    manager, _, _, calls, _ = harness
    for url in ['https://example.com/abcdefghijk', 'https://youtube.com/playlist?list=abc', 'file:///tmp/audio']:
        with pytest.raises(ValueError):
            manager.start(url)
    with pytest.raises(ValueError, match='return_option'):
        asyncio.run(server.start_transcription(URL, return_option='bad'))
    with pytest.raises(ValueError, match='Unknown'):
        asyncio.run(server.get_transcription('missing'))
    assert manager._worker is None
    assert not calls


@pytest.mark.parametrize('url', [
    'https://youtu.be/abcdefghijk?si=foo',
    'https://www.youtube.com/watch?v=abcdefghijk&list=foo',
    'https://m.youtube.com/shorts/abcdefghijk',
    'https://www.youtube.com/live/abcdefghijk',
    'https://www.youtube.com/embed/abcdefghijk',
    r'https://www.youtube.com/watch\?v\=abcdefghijk\&t\=10',
])
def test_canonical_urls(url):
    assert module.canonical_video_url(url) == URL


def test_http_requests_return_while_worker_is_blocked(harness):
    import httpx
    from mcp.server.transport_security import TransportSecuritySettings

    manager, entered, release, calls, _ = harness
    app = server.mcp.streamable_http_app(
        json_response=True, stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    async def scenario():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url='http://localhost',
                headers={'Accept': 'application/json, text/event-stream'},
            ) as client:
                async def rpc(method, params):
                    response = await asyncio.wait_for(client.post('/mcp', json={
                        'jsonrpc': '2.0', 'id': 1, 'method': method, 'params': params,
                    }), timeout=2)
                    assert response.status_code == 200, response.text
                    data = response.json()
                    assert 'error' not in data, data
                    return data['result']

                discovery = await rpc('tools/list', {})
                assert {t['name'] for t in discovery['tools']} == {
                    'start_transcription', 'get_transcription', 'transcribe_video',
                }
                first = await rpc('tools/call', {
                    'name': 'start_transcription', 'arguments': {'url': URL},
                })
                job_id = first['structuredContent']['job_id']
                assert await asyncio.to_thread(entered.wait, 2)
                # Simulate a lost response and a retry from a fresh HTTP request.
                retry = await rpc('tools/call', {
                    'name': 'transcribe_video', 'arguments': {'url': URL},
                })
                assert retry['structuredContent']['job_id'] == job_id
                poll = await rpc('tools/call', {
                    'name': 'get_transcription', 'arguments': {'job_id': job_id},
                })
                assert poll['structuredContent']['status'] == 'running'
                assert not release.is_set()
                release.set()
                await asyncio.to_thread(manager._queue.join)
                done = await rpc('tools/call', {
                    'name': 'get_transcription',
                    'arguments': {'job_id': job_id, 'return_option': 'all'},
                })
                assert done['structuredContent']['result']['option_1_single_line'] == 'Hello.'
                assert len(calls) == 1

    asyncio.run(scenario())
