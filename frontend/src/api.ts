import type {
  ApiError,
  AskResponse,
  DocumentRecord,
  DocumentsResponse,
  ModelsResponse,
  Settings,
} from './types'

const API_URL = (import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000').replace(/\/$/, '')

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${API_URL}${path}`, init)
  } catch {
    throw new Error('Could not connect to the API. Check that the local backend is running.')
  }
  const body = await response.json().catch(() => ({}))
  if (!response.ok) {
    const detail = body.detail
    const message = typeof detail === 'string'
      ? detail
      : Array.isArray(detail) && detail[0]?.msg
        ? detail[0].msg
        : 'The request could not be completed.'
    const error = new Error(message) as ApiError
    error.status = response.status
    throw error
  }
  return body as T
}

export const api = {
  health: () => request<{ status: string; service: string; pipeline_version?: string }>('/health'),
  documents: () => request<DocumentsResponse>('/documents'),
  document: (uploadId: string) => request<{ document: DocumentRecord }>(`/documents/${encodeURIComponent(uploadId)}`),
  deleteDocument: (uploadId: string) => request<{ deleted: boolean; upload_id: string }>(
    `/documents/${encodeURIComponent(uploadId)}`,
    { method: 'DELETE' },
  ),
  clearDocuments: () => request<{ deleted_count: number }>('/documents', { method: 'DELETE' }),
  ask: (payload: {
    question: string
    top_k: number
    selected_upload_ids?: string[]
    conversation_history?: { role: 'user' | 'assistant'; content: string }[]
    detailed_sources?: boolean
  }) => request<AskResponse>('/ask', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  }),
  models: () => request<ModelsResponse>('/models'),
  settings: () => request<Settings>('/settings'),
  saveSettings: (settings: Settings) => request<Settings>('/settings', {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(settings),
  }),
}

export function uploadDocument(file: File, onProgress: (progress: number) => void): Promise<DocumentRecord> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', `${API_URL}/upload`)
    xhr.upload.onprogress = (event) => {
      if (event.lengthComputable) onProgress(Math.round((event.loaded / event.total) * 100))
    }
    xhr.onload = () => {
      let body: Record<string, unknown> = {}
      try {
        body = JSON.parse(xhr.responseText) as Record<string, unknown>
      } catch {
        // The API may return a non-JSON error body.
      }
      if (xhr.status < 200 || xhr.status >= 300) {
        const detail = body.detail
        reject(new Error(typeof detail === 'string' ? detail : 'This file could not be uploaded.'))
        return
      }
      onProgress(100)
      resolve(body as unknown as DocumentRecord)
    }
    xhr.onerror = () => reject(new Error('Could not connect to the API. Check that the local backend is running.'))
    xhr.onabort = () => reject(new Error('Upload cancelled.'))
    const data = new FormData()
    data.append('file', file)
    xhr.send(data)
  })
}

export function documentFileUrl(uploadId: string): string {
  return `${API_URL}/documents/${encodeURIComponent(uploadId)}/file`
}
