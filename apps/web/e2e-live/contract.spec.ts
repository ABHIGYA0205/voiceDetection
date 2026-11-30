import { test, expect, type Page } from '@playwright/test';

const missingPreviewUrl = 'http://127.0.0.1:5182';
const ALLOWED_QUALITY_STATUSES = [
  'empty',
  'silent',
  'clipped',
  'impulsive_interference',
  'tonal_interference',
  'noise_like',
  'low_energy',
  'marginal_snr',
  'clean',
] as const;

async function installSyntheticMicrophone(page: Page): Promise<void> {
  await page.addInitScript(() => {
    const context = new AudioContext();
    const oscillator = context.createOscillator();
    const destination = context.createMediaStreamDestination();
    oscillator.frequency.value = 440;
    oscillator.connect(destination);
    oscillator.start();
    const originalGetUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (constraints) => {
      if (!constraints.audio) return originalGetUserMedia(constraints);
      const stream = destination.stream;
      for (const track of stream.getTracks()) {
        const originalStop = track.stop.bind(track);
        track.stop = () => {
          originalStop();
          oscillator.stop();
          void context.close();
        };
      }
      return stream;
    };
  });
}

function wavFixture(): Buffer {
  const sampleRate = 16000;
  const samples = sampleRate * 4;
  const data = Buffer.alloc(samples * 2);
  for (let i = 0; i < samples; i += 1) {
    data.writeInt16LE(Math.round(Math.sin((2 * Math.PI * 440 * i) / sampleRate) * 12000), i * 2);
  }
  const header = Buffer.alloc(44);
  header.write('RIFF', 0);
  header.writeUInt32LE(36 + data.length, 4);
  header.write('WAVEfmt ', 8);
  header.writeUInt32LE(16, 16);
  header.writeUInt16LE(1, 20);
  header.writeUInt16LE(1, 22);
  header.writeUInt32LE(sampleRate, 24);
  header.writeUInt32LE(sampleRate * 2, 28);
  header.writeUInt16LE(2, 32);
  header.writeUInt16LE(16, 34);
  header.write('data', 36);
  header.writeUInt32LE(data.length, 40);
  return Buffer.concat([header, data]);
}

function websocketFrameText(frame: unknown): string {
  const wrapped = frame as { payload?: unknown };
  const payload = wrapped.payload ?? frame;
  if (typeof payload === 'string') return payload;
  if (
    payload &&
    typeof payload === 'object' &&
    'type' in payload &&
    payload.type === 'Buffer' &&
    'data' in payload &&
    Array.isArray(payload.data)
  ) {
    return Buffer.from(payload.data).toString('utf8');
  }
  return '';
}

test.describe('VoiceShield live browser/API contract', () => {
  test('uses page readiness responses for mock and missing-checkpoint previews', async ({ page }) => {
    const mockReadyResponse = page.waitForResponse(
      (response) => response.url().endsWith('/api/v1/ready')
    );
    await page.goto('/');
    const mockResponse = await mockReadyResponse;
    expect(mockResponse.status()).toBe(200);
    const mockReady = await mockResponse.json();
    expect(mockReady.model_id).toBe('mock/aasist-l');
    expect(mockReady.provenance_status).toBe('mock');
    expect(mockReady.checkpoint_verified).toBe(false);
    expect(mockReady.config_hash).toMatch(/^[0-9a-f]{64}$/);
    await expect(page.locator('#mock-detector-badge')).toBeVisible();
    await expect(page.locator('#model-not-ready-banner')).toHaveCount(0);
    await expect(page.locator('#recording-state-pill')).toContainText('idle');

    const missingReadyResponse = page.waitForResponse(
      (response) => response.url().endsWith('/api/v1/ready')
    );
    await page.goto(missingPreviewUrl);
    const missingResponse = await missingReadyResponse;
    expect(missingResponse.status()).toBe(503);
    const missingBody = await missingResponse.json();
    expect(missingBody.detail.reason).toContain('checkpoint');
    await expect(page.locator('#model-not-ready-banner')).toBeVisible();
    await expect(page.locator('#model-not-ready-banner')).toContainText(
      missingBody.detail.reason
    );
    await expect(page.locator('#mock-detector-badge')).toHaveCount(0);
  });

  test('uploads a real WAV and renders the returned file contract', async ({ page }) => {
    const readyResponse = page.waitForResponse(
      (response) => response.url().endsWith('/api/v1/ready')
    );
    await page.goto('/');
    const ready = await (await readyResponse).json();
    await page.getByRole('tab', { name: /File Audio Analysis/i }).click();
    await page.locator('#audio-file-input').setInputFiles({
      name: 'r9-fixture.wav',
      mimeType: 'audio/wav',
      buffer: wavFixture(),
    });
    await expect(page.locator('#selected-file-badge')).toBeVisible();
    const analyzeButton = page.getByRole('button', { name: /Analyze Audio File/i });
    await expect(analyzeButton).toBeEnabled();
    const [response] = await Promise.all([
      page.waitForResponse((candidate) => candidate.url().includes('/api/v1/analyze/file')),
      analyzeButton.click(),
    ]);
    expect(response.status()).toBe(200);
    const result = await response.json();
    expect(result.is_mock_detector).toBe(true);
    expect(result.score_is_calibrated).toBe(false);
    expect(result.config_hash).toBe(ready.config_hash);
    expect(result.metadata.is_mock_detector).toBe(true);
    expect(result.metadata.provenance_status).toBe('mock');
    expect(result.metadata.checkpoint_sha256).toBeNull();
    expect(result.disclaimers.advisory_action).toMatch(/advisory/i);
    expect(result.disclaimers.fraud_probability).toMatch(/not/i);
    expect(result.disclaimers.identity_proof).toMatch(/not/i);
    expect(result.disclaimers.capture_boundary).toMatch(/browser/i);

    // Stage B1: assert file-level reliability counters & flags
    expect(typeof result.reliable_window_count).toBe('number');
    expect(typeof result.limited_reliability_window_count).toBe('number');
    expect(typeof result.insufficient_reliability_window_count).toBe('number');
    expect(typeof result.degraded_quality_window_count).toBe('number');
    expect(typeof result.quality_origin_verdict_allowed).toBe('boolean');
    expect(
      result.reliable_window_count +
        result.limited_reliability_window_count +
        result.insufficient_reliability_window_count
    ).toBe(result.total_windows);
    expect(result.degraded_quality_window_count).toBeGreaterThanOrEqual(
      result.limited_reliability_window_count
    );

    expect(Array.isArray(result.windows)).toBe(true);
    expect(result.windows.length).toBe(result.total_windows);
    for (const win of result.windows) {
      expect(win.input_reliability).toBeDefined();
      expect(['reliable', 'limited', 'insufficient']).toContain(win.input_reliability.state);
      expect(typeof win.input_reliability.origin_verdict_allowed).toBe('boolean');
      expect(Array.isArray(win.input_reliability.reasons)).toBe(true);
      expect(win.quality_status).toBeDefined();
      expect(typeof win.quality_status.peak_level).toBe('number');
      expect(typeof win.quality_status.rms).toBe('number');
      expect(typeof win.quality_status.clipping_fraction).toBe('number');
      expect(typeof win.quality_status.is_clipped).toBe('boolean');
      expect(typeof win.quality_status.is_silent).toBe('boolean');
      expect(typeof win.quality_status.snr_db_estimate).toBe('number');
      expect(ALLOWED_QUALITY_STATUSES).toContain(
        win.quality_status.quality_status
      );
      expect((win.quality_status as Record<string, unknown>).rms_level).toBeUndefined();
      expect((win.quality_status as Record<string, unknown>).clipping_ratio).toBeUndefined();
    }

    await expect(page.locator('.file-results-card')).toBeVisible();
    await expect(page.locator('.threshold-provenance-banner')).toContainText(
      'Uncalibrated model output'
    );
    await expect(page.locator('.file-results-card')).toContainText('Advisory Verdict');
    await expect(page.locator('.reliability-summary-card')).toBeVisible();
    await expect(page.locator('.badge-quality').first()).toBeVisible();
  });

  test('drives the real React microphone path through native proxied WebSocket traffic', async ({
    page,
  }) => {
    await installSyntheticMicrophone(page);
    const sockets: {
      url: string;
      sent: string[];
      received: string[];
      binary: number;
      closed: boolean;
      sequence: string[];
    }[] = [];
    page.on('websocket', (socket) => {
      if (!socket.url().endsWith('/api/v1/stream')) return;
      const observed = {
        url: socket.url(),
        sent: [],
        received: [],
        binary: 0,
        closed: false,
        sequence: [],
      };
      sockets.push(observed);
      socket.on('framesent', (payload) => {
        const text = websocketFrameText(payload);
        try {
          JSON.parse(text);
          observed.sent.push(text);
          observed.sequence.push(`sent:${JSON.parse(text).type}`);
        } catch {
          observed.binary += 1;
          observed.sequence.push('sent:binary');
        }
      });
      socket.on('framereceived', (payload) => {
        const text = websocketFrameText(payload);
        try {
          JSON.parse(text);
          observed.received.push(text);
          observed.sequence.push(`received:${JSON.parse(text).type}`);
        } catch {
          // The live contract only needs structured server events.
        }
      });
      socket.on('close', () => {
        observed.closed = true;
        observed.sequence.push('close');
      });
    });

    const readyResponse = page.waitForResponse(
      (response) => response.url().endsWith('/api/v1/ready')
    );
    await page.goto('/');
    const ready = await (await readyResponse).json();
    await page.getByRole('button', { name: /Start Microphone Stream/i }).click();

    await expect.poll(() => sockets.length, { timeout: 15000 }).toBe(1);
    const socket = sockets[0];
    expect(socket.url).toMatch(/^ws:\/\/127\.0\.0\.1:5181\/api\/v1\/stream$/);
    await expect.poll(
      () => socket.sent.filter((frame) => JSON.parse(frame).type === 'start').length,
      { timeout: 15000 }
    ).toBe(1);
    await expect(page.locator('#connection-state-pill')).toContainText('connected', {
      timeout: 15000,
    });
    await expect.poll(
      () => socket.received.some((frame) => JSON.parse(frame).type === 'session_started'),
      { timeout: 15000 }
    ).toBe(true);
    const sessionStarted = JSON.parse(
      socket.received.find((frame) => JSON.parse(frame).type === 'session_started') as string
    );
    expect(sessionStarted.is_mock_detector).toBe(true);
    expect(sessionStarted.config_hash).toBe(ready.config_hash);
    await expect.poll(() => socket.binary, { timeout: 30000 }).toBeGreaterThan(0);
    await expect.poll(
      () => socket.received.some((frame) => JSON.parse(frame).type === 'window_result'),
      { timeout: 30000 }
    ).toBe(true);
    await expect.poll(async () => {
      const currentReceivedWindows = socket.received
        .map((frame) => {
          try {
            return JSON.parse(frame);
          } catch {
            return null;
          }
        })
        .filter((frame): frame is Record<string, any> => frame !== null && frame.type === 'window_result');
      const currentReceivedIndices = currentReceivedWindows.map((frame) => frame.window_index);
      const currentDisplayedIndices = await page.locator('.timeline-idx').evaluateAll((nodes) =>
        nodes.map((node) => Number(node.textContent?.match(/\d+/)?.[0]))
      );
      if (currentDisplayedIndices.length === 0 || currentReceivedIndices.length === 0) {
        return false;
      }
      if (currentDisplayedIndices.length !== currentReceivedIndices.length) {
        return false;
      }
      const sortedDisplayed = [...currentDisplayedIndices].sort((a, b) => a - b);
      const sortedReceived = [...currentReceivedIndices].sort((a, b) => a - b);
      return (
        new Set(sortedDisplayed).size === sortedDisplayed.length &&
        sortedDisplayed.every((val, idx) => val === sortedReceived[idx])
      );
    }, { timeout: 15000 }).toBe(true);

    const receivedWindows = socket.received
      .map((frame) => JSON.parse(frame))
      .filter((frame) => frame.type === 'window_result');

    // Stage B1: assert per-window input_reliability from live backend
    const firstLiveWin = receivedWindows[0];
    expect(firstLiveWin.input_reliability).toBeDefined();
    expect(['reliable', 'limited', 'insufficient']).toContain(firstLiveWin.input_reliability.state);
    expect(typeof firstLiveWin.input_reliability.origin_verdict_allowed).toBe('boolean');
    expect(Array.isArray(firstLiveWin.input_reliability.reasons)).toBe(true);

    expect(firstLiveWin.quality_status).toBeDefined();
    expect(typeof firstLiveWin.quality_status.peak_level).toBe('number');
    expect(typeof firstLiveWin.quality_status.rms).toBe('number');
    expect(typeof firstLiveWin.quality_status.clipping_fraction).toBe('number');
    expect(typeof firstLiveWin.quality_status.is_clipped).toBe('boolean');
    expect(typeof firstLiveWin.quality_status.is_silent).toBe('boolean');
    expect(typeof firstLiveWin.quality_status.snr_db_estimate).toBe('number');
    expect(ALLOWED_QUALITY_STATUSES).toContain(
      firstLiveWin.quality_status.quality_status
    );
    expect((firstLiveWin.quality_status as Record<string, unknown>).rms_level).toBeUndefined();
    expect((firstLiveWin.quality_status as Record<string, unknown>).clipping_ratio).toBeUndefined();

    await expect(page.locator('.timeline-card .badge-quality').first()).toBeVisible();
    await expect(page.locator('#status-heading')).not.toContainText('Calibrated');

    await page.getByRole('button', { name: /Stop Stream/i }).click();
    await expect.poll(
      () => socket.sent.filter((frame) => JSON.parse(frame).type === 'stop').length,
      { timeout: 5000 }
    ).toBe(1);
    await expect.poll(
      () => socket.received.some((frame) => JSON.parse(frame).type === 'session_stopped'),
      { timeout: 15000 }
    ).toBe(true);

    // Stage B1: assert final WebSocket stop status and counters
    const sessionStopped = JSON.parse(
      socket.received.find((frame) => JSON.parse(frame).type === 'session_stopped') as string
    );
    expect(sessionStopped.status).toBeDefined();
    expect(['success', 'limited_reliability', 'insufficient_evidence', 'error']).toContain(sessionStopped.status);
    expect(['low', 'uncertain', 'high', 'insufficient_evidence']).toContain(sessionStopped.final_decision_state);
    expect(typeof sessionStopped.total_windows_generated).toBe('number');
    expect(typeof sessionStopped.total_windows_evaluated).toBe('number');
    expect(typeof sessionStopped.total_windows_dropped).toBe('number');
    expect(sessionStopped.total_windows_evaluated + sessionStopped.total_windows_dropped).toBe(
      sessionStopped.total_windows_generated
    );
    expect(typeof sessionStopped.reliable_window_count).toBe('number');
    expect(typeof sessionStopped.limited_reliability_window_count).toBe('number');
    expect(typeof sessionStopped.insufficient_reliability_window_count).toBe('number');
    expect(typeof sessionStopped.degraded_quality_window_count).toBe('number');
    expect(typeof sessionStopped.quality_origin_verdict_allowed).toBe('boolean');
    expect(
      sessionStopped.reliable_window_count +
        sessionStopped.limited_reliability_window_count +
        sessionStopped.insufficient_reliability_window_count
    ).toBe(sessionStopped.total_windows_generated);
    expect(sessionStopped.degraded_quality_window_count).toBeGreaterThanOrEqual(
      sessionStopped.limited_reliability_window_count
    );

    await expect.poll(() => socket.closed, { timeout: 15000 }).toBe(true);
    expect(socket.sequence.indexOf('received:session_stopped')).toBeLessThan(
      socket.sequence.indexOf('close')
    );
    await expect(page.locator('#recording-state-pill')).toContainText('idle');
    await expect(page.locator('#connection-state-pill')).toContainText('disconnected');
    await expect(page.getByRole('button', { name: /Start Microphone Stream/i })).toBeVisible();
    await expect(page.locator('#stream-error-alert')).toHaveCount(0);
  });
});
