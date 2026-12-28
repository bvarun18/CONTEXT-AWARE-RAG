import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { api, documentFileUrl, uploadDocument } from './api'
import {
  AlertIcon,
  ArrowUpRightIcon,
  ChatIcon,
  CheckIcon,
  ChevronDownIcon,
  CloseIcon,
  CopyIcon,
  FileIcon,
  LayersIcon,
  MoonIcon,
  PlusIcon,
  RefreshIcon,
  SearchIcon,
  SendIcon,
  SettingsIcon,
  ShieldCheckIcon,
  SparkleIcon,
  SunIcon,
  TrashIcon,
  UploadIcon,
} from './components/Icons'
import { RetrievalTracePanel } from './components/RetrievalTrace'
import type { ChatMessage, ChatSession, DocumentRecord, Settings, Source } from './types'
import './workspace.css'

const CHAT_STORAGE = 'context-rag-chats-v1'
const THEME_STORAGE = 'context-rag-theme'

const STARTER_PROMPTS = [
  {
    title: 'Summarize the main goal',
    query: 'What is the aim of this project and its key objectives?',
  },
  {
    title: 'Explain the methodology',
    query: 'What technologies and methods are used in the proposed system?',
  },
  {
    title: 'Review limitations & future work',
    query: 'What are the limitations of existing approaches and future enhancements?',
  },
]

const nowIso = () => new Date().toISOString()
const makeId = () => `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
function loadSavedChats(): ChatSession[] {
  try {
    const saved = localStorage.getItem(CHAT_STORAGE)
    const parsed = saved ? (JSON.parse(saved) as ChatSession[]) : []
    // Drop any empty or placeholder conversations.
    return Array.isArray(parsed)
      ? parsed.filter((chat) => Array.isArray(chat.messages) && chat.messages.length > 0)
      : []
  } catch {
    return []
  }
}

type UploadItem = {
  key: string
  name: string
  progress: number
  status: 'uploading' | 'done' | 'error'
  error?: string
}

type ConfirmDialog =
  | { kind: 'delete'; document: DocumentRecord }
  | { kind: 'delete-selected'; uploadIds: string[] }
  | { kind: 'clear' }
  | null

function shortTitle(text: string, maxLen = 44): string {
  const clean = text.replace(/\s+/g, ' ').trim()
  if (clean.length <= maxLen) return clean
  const cut = clean.slice(0, maxLen)
  const lastSpace = cut.lastIndexOf(' ')
  return `${(lastSpace > 16 ? cut.slice(0, lastSpace) : cut).trim()}…`
}

function InlineRichText({
  text,
  sources,
  onSource,
}: {
  text: string
  sources: Source[]
  onSource: (source: Source) => void
}) {
  // Split inline citations (with any trailing punctuation) and **bold** spans cleanly.
  const tokens = text.split(/(\[\d+(?:\s*,\s*\d+)*\][.,;:!?]?|\*\*[^*]+\*\*)/g)
  return (
    <>
      {tokens.map((token, index) => {
        const citeMatch = token.match(/^\[(\d+(?:\s*,\s*\d+)*)\]([.,;:!?]?)$/)
        if (citeMatch) {
          const trailingPunct = citeMatch[2]
          const buttons = citeMatch[1].split(',').map((value) => {
            const citation = Number(value.trim())
            const source = sources.find((item) => item.citation_id === citation)
            return source ? (
              <button
                className="citation-link"
                type="button"
                key={`${index}-${citation}`}
                onClick={() => onSource(source)}
                aria-label={`Inspect source ${citation}`}
                title={`${source.file_name}${source.section_heading ? ` · ${source.section_heading}` : ''}`}
              >
                {citation}
              </button>
            ) : (
              `[${citation}]`
            )
          })
          return trailingPunct ? (
            <span key={index} style={{ whiteSpace: 'nowrap' }}>
              {buttons}
              {trailingPunct}
            </span>
          ) : (
            buttons
          )
        }
        const boldMatch = token.match(/^\*\*([^*]+)\*\*$/)
        if (boldMatch) {
          return <strong key={index}>{boldMatch[1]}</strong>
        }
        return token
      })}
    </>
  )
}

function CitationAnswer({
  answer,
  sources,
  onSource,
}: {
  answer: string
  sources: Source[]
  onSource: (source: Source) => void
}) {
  const lines = answer.split(/\r?\n/)
  const blocks: Array<{ kind: 'list'; items: string[] } | { kind: 'p'; text: string }> = []

  for (const rawLine of lines) {
    const line = rawLine.trim()
    if (!line) continue
    const bulletMatch = line.match(/^(?:[-*+•]|\d+\.)\s+(.+)$/)
    if (bulletMatch) {
      const last = blocks[blocks.length - 1]
      if (last && last.kind === 'list') {
        last.items.push(bulletMatch[1])
      } else {
        blocks.push({ kind: 'list', items: [bulletMatch[1]] })
      }
    } else {
      blocks.push({ kind: 'p', text: line })
    }
  }

  return (
    <div className="rich-answer">
      {blocks.map((block, idx) =>
        block.kind === 'list' ? (
          <ul className="answer-list" key={idx}>
            {block.items.map((item, itemIdx) => (
              <li key={itemIdx}>
                <InlineRichText text={item} sources={sources} onSource={onSource} />
              </li>
            ))}
          </ul>
        ) : (
          <p className="answer-paragraph" key={idx}>
            <InlineRichText text={block.text} sources={sources} onSource={onSource} />
          </p>
        ),
      )}
    </div>
  )
}

function StatusBadge({ result }: { result: NonNullable<ChatMessage['result']> }) {
  if (result.verification_status === 'clarification_needed') {
    return <span className="status-badge badge-abstained">Needs Clarification</span>
  }
  if (result.generation_status === 'partial_comparison' || result.verification_status === 'partial') {
    return (
      <span className="status-badge badge-excerpt">
        <AlertIcon size={12} /> Partial Evidence
      </span>
    )
  }
  if (result.generation_status === 'partial_verification') {
    return (
      <span className="status-badge badge-excerpt">
        <ShieldCheckIcon size={12} /> Verified + Excerpt
      </span>
    )
  }
  if (result.answer_method === 'source_excerpt') {
    return <span className="status-badge badge-excerpt">Document Excerpt</span>
  }
  if (result.answer_verified) {
    return (
      <span className="status-badge badge-verified">
        <ShieldCheckIcon size={12} /> Verified
      </span>
    )
  }
  if (result.verification_status === 'abstained') {
    return <span className="status-badge badge-abstained">Insufficient Evidence</span>
  }
  return <span className="status-badge badge-unverified">Unverified</span>
}

function App() {
  const [documents, setDocuments] = useState<DocumentRecord[]>([])
  const [docsLoading, setDocsLoading] = useState(true)
  const [docsError, setDocsError] = useState('')
  const [apiOnline, setApiOnline] = useState<boolean | null>(null)
  const [search, setSearch] = useState('')
  const [selectedIds, setSelectedIds] = useState<string[]>([])
  const [uploads, setUploads] = useState<UploadItem[]>([])
  const [dragging, setDragging] = useState(false)
  const [chats, setChats] = useState<ChatSession[]>(() => loadSavedChats())
  const [activeChatId, setActiveChatId] = useState<string | null>(() => loadSavedChats()[0]?.id ?? null)
  const [theme, setTheme] = useState<'light' | 'dark'>(() =>
    localStorage.getItem(THEME_STORAGE) === 'light' ? 'light' : 'dark',
  )
  const [question, setQuestion] = useState('')
  const [topK, setTopK] = useState(3)
  const [asking, setAsking] = useState(false)
  const [askError, setAskError] = useState('')
  const [retryQuestion, setRetryQuestion] = useState('')
  const [copiedId, setCopiedId] = useState<string | null>(null)
  const [dialog, setDialog] = useState<ConfirmDialog>(null)
  const [detailDocument, setDetailDocument] = useState<DocumentRecord | null>(null)
  const [sourceDetail, setSourceDetail] = useState<Source | null>(null)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [settings, setSettings] = useState<Settings | null>(null)
  const [models, setModels] = useState<string[]>([])
  const [settingsLoading, setSettingsLoading] = useState(false)
  const [settingsSaving, setSettingsSaving] = useState(false)
  const [settingsMessage, setSettingsMessage] = useState('')
  const [libraryOpen, setLibraryOpen] = useState(true)
  const [historyOpen, setHistoryOpen] = useState(true)
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const bottomRef = useRef<HTMLDivElement>(null)

  const activeChat = activeChatId ? chats.find((chat) => chat.id === activeChatId) ?? null : null
  const messages = activeChat?.messages || []

  useEffect(() => {
    const nonEmpty = chats.filter((chat) => chat.messages.length > 0)
    localStorage.setItem(CHAT_STORAGE, JSON.stringify(nonEmpty))
  }, [chats])

  useEffect(() => {
    localStorage.setItem(THEME_STORAGE, theme)
    document.documentElement.dataset.theme = theme
  }, [theme])

  const loadDocuments = useCallback(async () => {
    setDocsError('')
    try {
      const result = await api.documents()
      setDocuments(result.documents || [])
      setApiOnline(true)
    } catch (error) {
      setDocsError(error instanceof Error ? error.message : 'Could not load documents.')
      setApiOnline(false)
    } finally {
      setDocsLoading(false)
    }
  }, [])

  useEffect(() => {
    let active = true
    void api.settings().then((current) => {
      if (active && typeof current.top_k === 'number') {
        setSettings(current)
        setTopK(current.top_k)
      }
    }).catch(() => undefined)

    void api.documents().then((result) => {
      if (active) {
        setDocuments(result.documents || [])
        setApiOnline(true)
      }
    }).catch((error: unknown) => {
      if (active) {
        setDocsError(error instanceof Error ? error.message : 'Could not load documents.')
        setApiOnline(false)
      }
    }).finally(() => {
      if (active) setDocsLoading(false)
    })

    return () => {
      active = false
    }
  }, [])

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' })
  }, [messages.length, asking])

  const startNewChat = useCallback(() => {
    setActiveChatId(null)
    setQuestion('')
    setAskError('')
    setRetryQuestion('')
    setSidebarOpen(false)
  }, [])

  useEffect(() => {
    function handleKeyboard(event: KeyboardEvent) {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault()
        startNewChat()
      }
      if (event.key === 'Escape') {
        if (dialog) setDialog(null)
        else if (sourceDetail) setSourceDetail(null)
        else if (detailDocument) setDetailDocument(null)
        else if (settingsOpen) setSettingsOpen(false)
        else if (sidebarOpen) setSidebarOpen(false)
      }
    }
    window.addEventListener('keydown', handleKeyboard)
    return () => window.removeEventListener('keydown', handleKeyboard)
  }, [dialog, detailDocument, settingsOpen, sourceDetail, sidebarOpen, startNewChat])

  const filteredDocuments = useMemo(
    () =>
      documents.filter((doc) =>
        `${doc.file_name} ${doc.file_type}`.toLowerCase().includes(search.toLowerCase()),
      ),
    [documents, search],
  )

  function deleteChat(chatId: string) {
    setChats((current) => {
      const next = current.filter((chat) => chat.id !== chatId)
      if (chatId === activeChatId) {
        setActiveChatId(next[0]?.id ?? null)
      }
      return next
    })
  }

  async function submitQuestion(text = question, retry = false) {
    const trimmed = text.trim()
    if (!trimmed || asking) return
    if (!documents.length) {
      setAskError('Upload at least one document before asking a question.')
      return
    }
    const prior = activeChat?.messages || []
    const alreadyAdded = retry && prior.at(-1)?.role === 'user' && prior.at(-1)?.content === trimmed
    const conversation = (alreadyAdded ? prior.slice(0, -1) : prior)
      .filter((message) => message.role === 'user' || message.result)
      .map((message) => ({ role: message.role, content: message.content }))

    let targetChatId = activeChat?.id ?? null
    if (!alreadyAdded) {
      const userMessage: ChatMessage = {
        id: makeId(),
        role: 'user',
        content: trimmed,
        createdAt: nowIso(),
      }
      if (!targetChatId) {
        const newSession: ChatSession = {
          id: makeId(),
          title: shortTitle(trimmed),
          messages: [userMessage],
          updatedAt: nowIso(),
        }
        targetChatId = newSession.id
        setActiveChatId(targetChatId)
        setChats((current) => [newSession, ...current])
      } else {
        const chatIdToUpdate = targetChatId
        setChats((current) =>
          current.map((chat) =>
            chat.id === chatIdToUpdate
              ? {
                  ...chat,
                  title: chat.messages.length ? chat.title : shortTitle(trimmed),
                  messages: [...chat.messages, userMessage],
                  updatedAt: nowIso(),
                }
              : chat,
          ),
        )
      }
    }

    setQuestion('')
    setAskError('')
    setRetryQuestion('')
    setAsking(true)
    try {
      const result = await api.ask({
        question: trimmed,
        top_k: Number(topK),
        selected_upload_ids: selectedIds.length ? selectedIds : undefined,
        conversation_history: conversation,
        detailed_sources: true,
      })
      const answerMessage: ChatMessage = {
        id: makeId(),
        role: 'assistant',
        content: result.answer,
        result,
        createdAt: nowIso(),
      }
      if (targetChatId) {
        const chatIdToUpdate = targetChatId
        setChats((current) =>
          current.map((chat) =>
            chat.id === chatIdToUpdate
              ? { ...chat, messages: [...chat.messages, answerMessage], updatedAt: nowIso() }
              : chat,
          ),
        )
      }
    } catch (error) {
      setAskError(error instanceof Error ? error.message : 'The answer could not be generated.')
      setRetryQuestion(trimmed)
    } finally {
      setAsking(false)
    }
  }

  async function uploadFiles(files: FileList | File[]) {
    const allFiles = Array.from(files)
    const valid = allFiles.filter((file) => /\.(pdf|docx|html?|txt)$/i.test(file.name))
    const invalid = allFiles.filter((file) => !valid.includes(file))
    if (invalid.length) {
      setUploads((current) => [
        ...current,
        ...invalid.map((file) => ({
          key: makeId(),
          name: file.name,
          progress: 0,
          status: 'error' as const,
          error: 'Unsupported format. Use PDF, DOCX, HTML, or TXT.',
        })),
      ])
    }
    for (const file of valid) {
      const key = makeId()
      setUploads((current) => [...current, { key, name: file.name, progress: 0, status: 'uploading' }])
      try {
        await uploadDocument(file, (progress) =>
          setUploads((current) =>
            current.map((item) => (item.key === key ? { ...item, progress } : item)),
          ),
        )
        setUploads((current) =>
          current.map((item) =>
            item.key === key ? { ...item, status: 'done', progress: 100 } : item,
          ),
        )
        await loadDocuments()
      } catch (error) {
        setUploads((current) =>
          current.map((item) =>
            item.key === key
              ? {
                  ...item,
                  status: 'error',
                  error: error instanceof Error ? error.message : 'Upload failed.',
                }
              : item,
          ),
        )
      }
    }
    if (fileInput.current) fileInput.current.value = ''
  }

  function toggleSelected(uploadId: string) {
    setSelectedIds((current) =>
      current.includes(uploadId)
        ? current.filter((value) => value !== uploadId)
        : [...current, uploadId],
    )
  }

  async function confirmDelete() {
    if (dialog?.kind === 'delete' && dialog.document) {
      try {
        await api.deleteDocument(dialog.document.upload_id)
        setDocuments((current) =>
          current.filter((doc) => doc.upload_id !== dialog.document.upload_id),
        )
        setSelectedIds((current) =>
          current.filter((value) => value !== dialog.document.upload_id),
        )
        setDetailDocument((current) =>
          current?.upload_id === dialog.document.upload_id ? null : current,
        )
      } catch (error) {
        setDocsError(error instanceof Error ? error.message : 'Could not delete the document.')
      }
    } else if (dialog?.kind === 'delete-selected' && dialog.uploadIds.length > 0) {
      const targetIds = dialog.uploadIds
      const results = await Promise.allSettled(
        targetIds.map((id) => api.deleteDocument(id)),
      )
      const deletedIds = new Set<string>()
      const failedCount = results.filter((result, idx) => {
        if (result.status === 'fulfilled') {
          deletedIds.add(targetIds[idx])
          return false
        }
        return true
      }).length
      if (deletedIds.size > 0) {
        setDocuments((current) =>
          current.filter((doc) => !deletedIds.has(doc.upload_id)),
        )
        setSelectedIds((current) =>
          current.filter((value) => !deletedIds.has(value)),
        )
        setDetailDocument((current) =>
          current && deletedIds.has(current.upload_id) ? null : current,
        )
      }
      if (failedCount > 0) {
        setDocsError(
          `Could not delete ${failedCount} selected ${failedCount === 1 ? 'document' : 'documents'}.`,
        )
      }
    } else if (dialog?.kind === 'clear') {
      try {
        await api.clearDocuments()
        setDocuments([])
        setSelectedIds([])
        setDetailDocument(null)
      } catch (error) {
        setDocsError(error instanceof Error ? error.message : 'Could not clear the library.')
      }
    }
    setDialog(null)
  }

  async function openSettings() {
    setSettingsOpen(true)
    setSettingsLoading(true)
    setSettingsMessage('')
    try {
      const [current, available] = await Promise.all([api.settings(), api.models()])
      setSettings(current)
      setTopK(current.top_k)
      setModels(available.models || [])
    } catch (error) {
      setSettingsMessage(error instanceof Error ? error.message : 'Settings could not be loaded.')
    } finally {
      setSettingsLoading(false)
    }
  }

  async function saveSettings() {
    if (!settings) return
    setSettingsSaving(true)
    setSettingsMessage('')
    try {
      const saved = await api.saveSettings(settings)
      setSettings(saved)
      setTopK(saved.top_k)
      setSettingsMessage('Settings saved.')
    } catch (error) {
      setSettingsMessage(error instanceof Error ? error.message : 'Settings could not be saved.')
    } finally {
      setSettingsSaving(false)
    }
  }

  function copyAnswer(message: ChatMessage) {
    navigator.clipboard?.writeText(message.content).then(() => {
      setCopiedId(message.id)
      window.setTimeout(() => setCopiedId((cur) => (cur === message.id ? null : cur)), 1600)
    }).catch(() => undefined)
  }

  function handleDrop(event: React.DragEvent<HTMLElement>) {
    event.preventDefault()
    setDragging(false)
    if (event.dataTransfer.files.length) void uploadFiles(event.dataTransfer.files)
  }

  return (
    <div
      className="app-frame"
      onDragOver={(event) => {
        event.preventDefault()
        setDragging(true)
      }}
      onDragLeave={(event) => {
        if (!event.currentTarget.contains(event.relatedTarget as Node)) setDragging(false)
      }}
      onDrop={handleDrop}
    >
      {dragging && (
        <div className="drop-overlay" aria-live="polite">
          <div className="drop-card">
            <span className="drop-icon"><UploadIcon size={28} /></span>
            <strong>Drop documents to index them</strong>
            <span>Supports PDF (with OCR), DOCX, HTML &amp; TXT</span>
          </div>
        </div>
      )}

      {sidebarOpen && (
        <div className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} />
      )}

      <aside className={`sidebar ${sidebarOpen ? 'is-open' : ''}`}>
        <div className="sidebar-brand-row">
          <a className="brand" href="#" onClick={(e) => e.preventDefault()} aria-label="ContextRAG home">
            <span className="brand-mark"><SparkleIcon size={16} /></span>
            <span className="brand-text">context<span>RAG</span></span>
          </a>
          <button
            type="button"
            className="icon-btn mobile-close"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close sidebar"
          >
            <CloseIcon size={16} />
          </button>
        </div>

        <button type="button" className="new-chat-btn" onClick={startNewChat}>
          <span className="new-chat-left"><PlusIcon size={15} /> New chat</span>
          <kbd>Ctrl K</kbd>
        </button>

        <section className="side-section">
          <button
            type="button"
            className="section-header"
            onClick={() => setLibraryOpen((v) => !v)}
            aria-expanded={libraryOpen}
          >
            <span>DOCUMENTS ({documents.length})</span>
            <ChevronDownIcon size={14} className={libraryOpen ? 'rot-open' : 'rot-closed'} />
          </button>

          {libraryOpen && (
            <div className="section-body">
              <div className="doc-toolbar">
                <div className="search-box">
                  <SearchIcon size={14} />
                  <input
                    aria-label="Search documents"
                    value={search}
                    onChange={(event) => setSearch(event.target.value)}
                    placeholder="Filter files…"
                  />
                </div>
                <button
                  type="button"
                  className="upload-mini-btn"
                  onClick={() => fileInput.current?.click()}
                  title="Upload documents"
                  aria-label="Upload documents"
                >
                  <UploadIcon size={15} />
                </button>
              </div>

              <div className="document-list">
                {docsLoading && <div className="empty-state">Loading documents…</div>}
                {!docsLoading && docsError && (
                  <div className="empty-state is-error">
                    <span>{docsError}</span>
                    <button type="button" onClick={() => void loadDocuments()}>Retry</button>
                  </div>
                )}
                {!docsLoading && !docsError && !filteredDocuments.length && (
                  <div className="empty-state">
                    <span>{search ? 'No matching files.' : 'No documents uploaded yet.'}</span>
                    {!search && (
                      <button type="button" onClick={() => fileInput.current?.click()}>
                        Upload a file
                      </button>
                    )}
                  </div>
                )}
                {filteredDocuments.map((doc) => {
                  const selected = selectedIds.includes(doc.upload_id)
                  const ext = (doc.file_type || 'doc').toUpperCase().slice(0, 4)
                  return (
                    <div className={`doc-row ${selected ? 'is-selected' : ''}`} key={doc.upload_id}>
                      <label className="doc-check" title={`Include ${doc.file_name} in queries`}>
                        <input
                          type="checkbox"
                          checked={selected}
                          onChange={() => toggleSelected(doc.upload_id)}
                        />
                      </label>
                      <button
                        type="button"
                        className="doc-open"
                        onClick={() => setDetailDocument(doc)}
                        title={`Inspect ${doc.file_name}`}
                      >
                        <span className={`file-badge ext-${ext.toLowerCase()}`}>{ext}</span>
                        <span className="doc-meta">
                          <strong>{doc.file_name}</strong>
                          <small>{doc.chunks_indexed ?? 0} chunks indexed</small>
                        </span>
                      </button>
                      <button
                        type="button"
                        className="doc-del"
                        onClick={() => setDialog({ kind: 'delete', document: doc })}
                        aria-label={`Delete ${doc.file_name}`}
                        title={`Delete ${doc.file_name}`}
                      >
                        <TrashIcon size={13} />
                      </button>
                    </div>
                  )
                })}
              </div>

              {documents.length > 0 && (
                <div className="library-footer-actions">
                  <button
                    type="button"
                    onClick={() =>
                      setSelectedIds(
                        selectedIds.length === documents.length
                          ? []
                          : documents.map((d) => d.upload_id),
                      )
                    }
                  >
                    {selectedIds.length === documents.length ? 'Clear selection' : 'Select all'}
                  </button>
                  {selectedIds.length > 0 ? (
                    <button
                      type="button"
                      className="danger-text"
                      onClick={() =>
                        setDialog({ kind: 'delete-selected', uploadIds: [...selectedIds] })
                      }
                    >
                      Delete selected ({selectedIds.length})
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="danger-text"
                      onClick={() => setDialog({ kind: 'clear' })}
                    >
                      Clear library
                    </button>
                  )}
                </div>
              )}
            </div>
          )}
        </section>

        <section className="side-section history-section">
          <button
            type="button"
            className="section-header"
            onClick={() => setHistoryOpen((v) => !v)}
            aria-expanded={historyOpen}
          >
            <span>CONVERSATIONS ({chats.length})</span>
            <ChevronDownIcon size={14} className={historyOpen ? 'rot-open' : 'rot-closed'} />
          </button>
          {historyOpen && (
            <div className="chat-history">
              {chats.length === 0 ? (
                <div className="empty-state">No conversations yet.</div>
              ) : (
                chats.map((chat) => (
                  <div
                    key={chat.id}
                    className={`history-row ${chat.id === activeChatId ? 'is-active' : ''}`}
                  >
                    <button
                      type="button"
                      className="history-btn"
                      onClick={() => {
                        setActiveChatId(chat.id)
                        setAskError('')
                        setSidebarOpen(false)
                      }}
                    >
                      <ChatIcon size={13} />
                      <span className="history-title">{chat.title}</span>
                    </button>
                    <button
                      type="button"
                      className="history-del"
                      onClick={() => deleteChat(chat.id)}
                      aria-label={`Delete conversation ${chat.title}`}
                      title="Delete conversation"
                    >
                      <TrashIcon size={13} />
                    </button>
                  </div>
                ))
              )}
            </div>
          )}
        </section>

        <div className="sidebar-footer">
          <div className={`api-status ${apiOnline ? 'is-online' : apiOnline === false ? 'is-offline' : ''}`}>
            <i />
            <span>{apiOnline ? 'Backend connected' : apiOnline === false ? 'Backend offline' : 'Connecting…'}</span>
          </div>
          <div className="footer-btn-row">
            <button type="button" className="footer-btn" onClick={() => void openSettings()}>
              <SettingsIcon size={15} /> Settings
            </button>
            <button
              type="button"
              className="footer-btn"
              onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
              aria-label="Toggle color theme"
            >
              {theme === 'dark' ? <SunIcon size={15} /> : <MoonIcon size={15} />}
              {theme === 'dark' ? 'Light' : 'Dark'}
            </button>
          </div>
        </div>
      </aside>

      <main className="main-panel">
        <header className="top-header">
          <div className="header-left">
            <button
              type="button"
              className="icon-btn mobile-menu-btn"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
            >
              <LayersIcon size={17} />
            </button>
            <div className="header-title">
              <strong>{activeChat?.title || 'New conversation'}</strong>
              <span className="scope-pill">
                {selectedIds.length === 0
                  ? `${documents.length} ${documents.length === 1 ? 'document' : 'documents'}`
                  : `${selectedIds.length} selected`}
              </span>
            </div>
          </div>
          <div className="header-actions">
            <button type="button" className="accent-outline-btn" onClick={() => fileInput.current?.click()}>
              <UploadIcon size={14} /> <span>Upload</span>
            </button>
          </div>
        </header>

        <section className={`conversation ${messages.length ? 'has-messages' : ''}`} aria-label="Conversation">
          {!messages.length && !asking && (
            <div className="welcome">
              <div className="welcome-glow" aria-hidden="true" />
              <div className="welcome-badge">
                <SparkleIcon size={14} />
                <span>HYBRID RAG · VERIFIED CITATIONS</span>
              </div>
              <h1>
                Ask your documents.<br />
                <span>See every piece of proof.</span>
              </h1>
              <p className="welcome-sub">
                Dynamic chunking, FAISS + BM25 hybrid retrieval, cross-encoder reranking, and
                citation-verified answers — with full step-by-step transparency.
              </p>

              <div className="pipeline-preview">
                <div className="pipe-pill"><SearchIcon size={13} /> Hybrid Retrieval</div>
                <span className="pipe-arrow">→</span>
                <div className="pipe-pill"><LayersIcon size={13} /> Cross-Encoder Rerank</div>
                <span className="pipe-arrow">→</span>
                <div className="pipe-pill"><ShieldCheckIcon size={13} /> Verified Grounding</div>
              </div>

              <div className="starter-grid">
                {STARTER_PROMPTS.map((item) => (
                  <button
                    type="button"
                    key={item.title}
                    className="starter-card"
                    onClick={() => void submitQuestion(item.query)}
                    disabled={!documents.length}
                  >
                    <div className="starter-card-head">
                      <strong>{item.title}</strong>
                      <ArrowUpRightIcon size={14} />
                    </div>
                    <span>{item.query}</span>
                  </button>
                ))}
              </div>

              {!documents.length && (
                <button
                  type="button"
                  className="welcome-upload-btn"
                  onClick={() => fileInput.current?.click()}
                >
                  <UploadIcon size={16} /> Upload your first document (PDF, DOCX, HTML, TXT)
                </button>
              )}
            </div>
          )}

          {messages.map((message) => (
            <article className={`message ${message.role}`} key={message.id}>
              {message.role === 'user' ? (
                <div className="user-bubble">{message.content}</div>
              ) : (
                <div className="assistant-row">
                  <div className="assistant-avatar">
                    <SparkleIcon size={15} />
                  </div>
                  <div className="assistant-card">
                    <div className="assistant-header">
                      <span className="assistant-name">ContextRAG</span>
                      {message.result && <StatusBadge result={message.result} />}
                      {message.result?.model && message.result.answer_method !== 'source_excerpt' && (
                        <span className="model-chip">{message.result.model}</span>
                      )}
                      <div className="assistant-actions">
                        {message.result?.question && (
                          <button
                            type="button"
                            className="copy-btn"
                            onClick={() => void submitQuestion(message.result!.question, true)}
                            disabled={asking}
                            title="Regenerate answer"
                          >
                            <RefreshIcon size={13} />
                            <span>Retry</span>
                          </button>
                        )}
                        <button
                          type="button"
                          className="copy-btn"
                          onClick={() => copyAnswer(message)}
                          title="Copy answer"
                        >
                          {copiedId === message.id ? <CheckIcon size={13} /> : <CopyIcon size={13} />}
                          <span>{copiedId === message.id ? 'Copied' : 'Copy'}</span>
                        </button>
                      </div>
                    </div>

                    {(message.result?.generation_status || message.result?.skipped_files?.length) && (
                      <div className="notice-banner">
                        <AlertIcon size={14} />
                        <span>
                          {message.result.generation_status === 'model_unavailable'
                            ? 'Local LLM is unavailable — showing verified excerpts directly from your document.'
                            : message.result.generation_status === 'verification_failed'
                              ? 'Generated draft could not pass claim verification — showing exact document excerpts instead.'
                              : message.result.generation_status === 'partial_comparison'
                                ? message.result.missing_subjects?.length
                                  ? `Supported evidence from your document(s) is shown below — missing evidence for: ${message.result.missing_subjects.join(', ')}.`
                                  : 'Supported evidence from your document(s) is shown below — one requested subject is missing.'
                                : message.result.generation_status === 'partial_verification'
                                ? message.result.fallback_files?.length
                                  ? `Verified per document — direct excerpt(s) used for ${message.result.fallback_files.join(', ')}.`
                                  : 'Verified per document — direct excerpt(s) used where a summary could not pass claim verification.'
                                : message.result.generation_status
                                  ? 'Verification service was unavailable — showing direct document excerpts.'
                                  : 'All relevant documents verified.'}
                          {message.result.skipped_files?.length
                            ? ` Skipped unrelated document(s): ${message.result.skipped_files.join(', ')}.`
                            : ''}
                        </span>
                      </div>
                    )}

                    <div className="answer-body">
                      <CitationAnswer
                        answer={message.content}
                        sources={message.result?.sources || []}
                        onSource={setSourceDetail}
                      />
                    </div>

                    {!!message.result?.unanswered_parts?.length && (
                      <div className="notice-banner is-subtle">
                        <AlertIcon size={14} />
                        <span>No supporting passage found for: {message.result.unanswered_parts.join('; ')}.</span>
                      </div>
                    )}

                    {message.result?.grounded && !!message.result.sources?.length && (
                      <div className="sources-section">
                        <span className="sources-label">CITED EVIDENCE</span>
                        <div className="sources-grid">
                          {message.result.sources.map((source) => (
                            <button
                              type="button"
                              key={source.citation_id}
                              className="source-chip-card"
                              onClick={() => setSourceDetail(source)}
                            >
                              <span className="source-num">{source.citation_id}</span>
                              <span className="source-chip-meta">
                                <strong>{source.file_name}</strong>
                                <small>
                                  {source.section_heading || 'Passage'}
                                  {source.page_number ? ` · p. ${source.page_number}` : ''}
                                </small>
                              </span>
                            </button>
                          ))}
                        </div>
                      </div>
                    )}

                    {message.result?.retrieval_trace && (
                      <RetrievalTracePanel
                        trace={message.result.retrieval_trace}
                        answerMethod={message.result.answer_method}
                        sources={message.result.sources || []}
                        fallbackSources={message.result.retrieved_sources || []}
                        onOpenSource={setSourceDetail}
                      />
                    )}
                  </div>
                </div>
              )}
            </article>
          ))}

          {asking && (
            <div className="assistant-row thinking-row">
              <div className="assistant-avatar is-pulsing">
                <SparkleIcon size={15} />
              </div>
              <div className="thinking-card">
                <strong>Retrieving evidence &amp; verifying answer</strong>
                <div className="thinking-steps">
                  <span>Query analysis</span>
                  <span>→</span>
                  <span>Hybrid FAISS + BM25</span>
                  <span>→</span>
                  <span>Rerank &amp; verify</span>
                </div>
              </div>
            </div>
          )}

          {askError && (
            <div className="error-card" role="alert">
              <AlertIcon size={16} />
              <div className="error-card-text">
                <strong>Request failed</strong>
                <p>{askError}</p>
              </div>
              {retryQuestion && (
                <button type="button" onClick={() => void submitQuestion(retryQuestion, true)}>
                  Retry
                </button>
              )}
            </div>
          )}

          <div ref={bottomRef} />
        </section>

        <div className="composer-wrap">
          <form
            className="composer"
            onSubmit={(event) => {
              event.preventDefault()
              void submitQuestion()
            }}
          >
            <textarea
              value={question}
              onChange={(event) => setQuestion(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === 'Enter' && !event.shiftKey) {
                  event.preventDefault()
                  void submitQuestion()
                }
              }}
              placeholder={
                documents.length
                  ? 'Ask a question grounded in your documents…'
                  : 'Upload a document to begin asking questions…'
              }
              aria-label="Ask your documents"
              rows={2}
              disabled={asking || !documents.length}
            />
            <div className="composer-bar">
              <div className="composer-hint">
                <span className="scope-dot" />
                <span>
                  Searching{' '}
                  <b>
                    {selectedIds.length === 0
                      ? 'all documents'
                      : `${selectedIds.length} selected`}
                  </b>
                </span>
                <button
                  type="button"
                  className="config-pill"
                  onClick={() => void openSettings()}
                  title="Change model or number of passages"
                >
                  {settings?.answer_model || 'llama3.2:3b'} · Top {topK}
                </button>
                {selectedIds.length > 0 && (
                  <button
                    type="button"
                    className="link-btn"
                    onClick={() => setSelectedIds([])}
                  >
                    Reset
                  </button>
                )}
              </div>
              <button
                type="submit"
                className="send-btn"
                disabled={!question.trim() || asking || !documents.length}
                aria-label="Send question"
              >
                {asking ? <span className="spinner" /> : <SendIcon size={16} />}
              </button>
            </div>
          </form>
        </div>
      </main>

      <input
        ref={fileInput}
        className="visually-hidden"
        type="file"
        multiple
        accept=".pdf,.docx,.html,.htm,.txt"
        onChange={(event) => {
          if (event.target.files) void uploadFiles(event.target.files)
        }}
      />

      {uploads.length > 0 && (
        <aside className="upload-toast" aria-label="Upload progress">
          <div className="upload-toast-head">
            <strong>Uploads</strong>
            <button type="button" className="icon-btn" onClick={() => setUploads([])} aria-label="Close">
              <CloseIcon size={14} />
            </button>
          </div>
          {uploads.map((item) => (
            <div className="upload-item" key={item.key}>
              <FileIcon size={15} />
              <div className="upload-item-body">
                <strong>{item.name}</strong>
                <small className={item.status === 'error' ? 'is-err' : ''}>
                  {item.status === 'error'
                    ? item.error
                    : item.status === 'done'
                      ? 'Indexed & ready'
                      : `Indexing… ${item.progress}%`}
                </small>
                <div className={`progress-bar ${item.status}`}>
                  <i style={{ width: `${item.progress}%` }} />
                </div>
              </div>
              {item.status === 'done' && <CheckIcon size={14} className="upload-ok" />}
            </div>
          ))}
        </aside>
      )}

      {detailDocument && (
        <div
          className="modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setDetailDocument(null)
          }}
        >
          <section className="modal-card" role="dialog" aria-modal="true" aria-labelledby="doc-title">
            <div className="modal-head">
              <div>
                <span className="modal-eyebrow">DOCUMENT</span>
                <h2 id="doc-title">{detailDocument.file_name}</h2>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setDetailDocument(null)}
                aria-label="Close"
              >
                <CloseIcon size={16} />
              </button>
            </div>
            <dl className="info-grid">
              <div>
                <dt>Format</dt>
                <dd>{(detailDocument.file_type || 'Unknown').toUpperCase()}</dd>
              </div>
              <div>
                <dt>Indexed chunks</dt>
                <dd>{detailDocument.chunks_indexed ?? 0}</dd>
              </div>
              <div>
                <dt>Status</dt>
                <dd className="status-inline">Ready for search</dd>
              </div>
              <div>
                <dt>Uploaded</dt>
                <dd>
                  {detailDocument.uploaded_at
                    ? new Date(detailDocument.uploaded_at).toLocaleDateString()
                    : '—'}
                </dd>
              </div>
            </dl>
            <div className="modal-actions">
              <button
                type="button"
                className="danger-btn"
                onClick={() => setDialog({ kind: 'delete', document: detailDocument })}
              >
                <TrashIcon size={14} /> Delete
              </button>
              <button
                type="button"
                className="primary-btn"
                onClick={() => {
                  toggleSelected(detailDocument.upload_id)
                  setDetailDocument(null)
                }}
              >
                {selectedIds.includes(detailDocument.upload_id)
                  ? 'Remove from filter'
                  : 'Filter chat to this file'}
              </button>
            </div>
          </section>
        </div>
      )}

      {sourceDetail && (
        <div
          className="modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setSourceDetail(null)
          }}
        >
          <section className="modal-card is-wide" role="dialog" aria-modal="true" aria-labelledby="src-title">
            <div className="modal-head">
              <div>
                <span className="modal-eyebrow">SOURCE EVIDENCE · [{sourceDetail.citation_id}]</span>
                <h2 id="src-title">{sourceDetail.file_name}</h2>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setSourceDetail(null)}
                aria-label="Close"
              >
                <CloseIcon size={16} />
              </button>
            </div>

            <div className="source-meta-row">
              {sourceDetail.section_heading && (
                <span className="meta-pill">{sourceDetail.section_heading}</span>
              )}
              {(sourceDetail.page_number || sourceDetail.page_numbers?.length) && (
                <span className="meta-pill">
                  Page{' '}
                  {(sourceDetail.page_numbers?.length
                    ? sourceDetail.page_numbers
                    : [sourceDetail.page_number]
                  )
                    .filter(Boolean)
                    .join(', ')}
                </span>
              )}
              {sourceDetail.score !== undefined && (
                <span className="meta-pill is-accent">Score {sourceDetail.score.toFixed(3)}</span>
              )}
              {!!sourceDetail.retrieval_methods?.length && (
                <span className="meta-pill">
                  {sourceDetail.retrieval_methods.map((m) => m.toUpperCase()).join(' + ')}
                </span>
              )}
            </div>

            <blockquote className="evidence-box">
              {sourceDetail.text || 'No excerpt text available.'}
            </blockquote>

            {sourceDetail.upload_id && sourceDetail.file_name.toLowerCase().endsWith('.pdf') && (
              <div className="pdf-frame-wrap">
                <div className="pdf-frame-head">
                  <span>ORIGINAL PDF</span>
                  <a
                    href={`${documentFileUrl(sourceDetail.upload_id)}${sourceDetail.page_number ? `#page=${sourceDetail.page_number}` : ''}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Open full PDF <ArrowUpRightIcon size={12} />
                  </a>
                </div>
                <iframe
                  title={`Preview ${sourceDetail.file_name}`}
                  src={`${documentFileUrl(sourceDetail.upload_id)}${sourceDetail.page_number ? `#page=${sourceDetail.page_number}&toolbar=0` : '#toolbar=0'}`}
                />
              </div>
            )}

            <div className="modal-actions">
              <button type="button" className="primary-btn" onClick={() => setSourceDetail(null)}>
                Close
              </button>
            </div>
          </section>
        </div>
      )}

      {settingsOpen && (
        <div
          className="modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setSettingsOpen(false)
          }}
        >
          <section className="modal-card" role="dialog" aria-modal="true" aria-labelledby="set-title">
            <div className="modal-head">
              <div>
                <span className="modal-eyebrow">CONFIGURATION</span>
                <h2 id="set-title">Model &amp; retrieval settings</h2>
              </div>
              <button
                type="button"
                className="icon-btn"
                onClick={() => setSettingsOpen(false)}
                aria-label="Close"
              >
                <CloseIcon size={16} />
              </button>
            </div>

            {settingsLoading && <div className="empty-state">Loading settings…</div>}
            {settings && !settingsLoading && (
              <div className="settings-form">
                <label className="field">
                  <span>Answer model</span>
                  <small>Local Ollama model used to draft grounded answers.</small>
                  <select
                    value={settings.answer_model}
                    onChange={(e) => setSettings({ ...settings, answer_model: e.target.value })}
                  >
                    {Array.from(new Set([settings.answer_model, ...models])).map((m) => (
                      <option key={m} value={m}>{m}</option>
                    ))}
                  </select>
                </label>

                <label className="field">
                  <span>Verifier model</span>
                  <small>Checks each factual claim against its cited excerpt.</small>
                  <select
                    value={settings.verifier_model || settings.answer_model}
                    onChange={(e) => setSettings({ ...settings, verifier_model: e.target.value })}
                  >
                    {Array.from(new Set([settings.verifier_model || settings.answer_model, ...models])).map((m) => (
                      <option key={m} value={m}>{m}</option>
                    ))}
                  </select>
                </label>

                <label className="field">
                  <span>Retrieved passages per answer</span>
                  <small>How many top-ranked chunks are passed into generation.</small>
                  <select
                    value={settings.top_k}
                    onChange={(e) => setSettings({ ...settings, top_k: Number(e.target.value) })}
                  >
                    {[1, 2, 3, 4, 5, 6, 8, 10].map((val) => (
                      <option key={val} value={val}>{val} passages</option>
                    ))}
                  </select>
                </label>
              </div>
            )}

            {settingsMessage && (
              <div className={`settings-msg ${settingsMessage.includes('could not') ? 'is-err' : ''}`}>
                {settingsMessage}
              </div>
            )}

            <div className="modal-actions">
              <button type="button" className="ghost-btn" onClick={() => setSettingsOpen(false)}>
                Cancel
              </button>
              <button
                type="button"
                className="primary-btn"
                disabled={!settings || settingsLoading || settingsSaving}
                onClick={() => void saveSettings()}
              >
                {settingsSaving ? 'Saving…' : 'Save changes'}
              </button>
            </div>
          </section>
        </div>
      )}

      {dialog && (
        <div
          className="modal-backdrop"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget) setDialog(null)
          }}
        >
          <section className="modal-card is-confirm" role="alertdialog" aria-modal="true">
            <div className="confirm-head">
              <AlertIcon size={20} />
              <h2>
                {dialog.kind === 'clear'
                  ? 'Clear entire library?'
                  : dialog.kind === 'delete-selected' && dialog.uploadIds.length > 1
                    ? `Delete ${dialog.uploadIds.length} selected documents?`
                    : 'Delete document?'}
              </h2>
            </div>
            <p className="confirm-body">
              {dialog.kind === 'clear'
                ? `This permanently deletes all ${documents.length} indexed documents.`
                : dialog.kind === 'delete-selected'
                  ? dialog.uploadIds.length === 1
                    ? `“${documents.find((doc) => doc.upload_id === dialog.uploadIds[0])?.file_name || 'Selected document'}” and its search index will be permanently removed.`
                    : `The ${dialog.uploadIds.length} selected documents and their search indexes will be permanently removed.`
                  : `“${dialog.document.file_name}” and its search index will be permanently removed.`}
            </p>
            <div className="modal-actions">
              <button type="button" className="ghost-btn" onClick={() => setDialog(null)}>
                Cancel
              </button>
              <button type="button" className="danger-btn" onClick={() => void confirmDelete()}>
                {dialog.kind === 'clear'
                  ? 'Clear library'
                  : dialog.kind === 'delete-selected' && dialog.uploadIds.length > 1
                    ? `Delete ${dialog.uploadIds.length} files`
                    : 'Delete'}
              </button>
            </div>
          </section>
        </div>
      )}
    </div>
  )
}

export default App
