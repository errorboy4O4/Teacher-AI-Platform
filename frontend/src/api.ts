import type { Health, ReadResult, StepResult } from './types'

export class ApiError extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly retry: boolean,
    /** Run state that already includes what the failed attempt used. */
    readonly token?: string,
    readonly retryAt = 0,
  ) {
    super(message)
  }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(path, init)
  } catch {
    throw new ApiError('The connection dropped. Check your network, then retry.', 'network', true)
  }
  const body = await response.json().catch(() => null)
  if (response.ok && body) return body as T
  if (typeof body?.error?.message === 'string' && body.error.message.trim()
      && typeof body.error.code === 'string' && typeof body.error.retry === 'boolean') {
    const { message, code, retry, token } = body.error
    const delay = Number(response.headers.get('Retry-After'))
    const retryAt = Number.isFinite(delay) && delay > 0 ? Date.now() + delay * 1000 : 0
    throw new ApiError(message, code, retry, typeof token === 'string' ? token : undefined, retryAt)
  }
  // The host answered instead of the app: its own size limit, timeout or crash page.
  if (response.status === 413) {
    throw new ApiError('The host refused this upload because it is too large.', 'too_large', false)
  }
  throw new ApiError(
    response.status === 504
      ? 'The host stopped this step because it ran too long.'
      : `The demo server did not answer properly (HTTP ${response.status}).`,
    'host',
    true,
  )
}

export const getHealth = () => call<Health>('/api/health')

export function readChapter(file: File) {
  const form = new FormData()
  form.append('file', file)
  return call<ReadResult>('/api/demo/read', { method: 'POST', body: form })
}

export const runStep = (token: string) =>
  call<StepResult>('/api/demo/step', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ token }),
  })
