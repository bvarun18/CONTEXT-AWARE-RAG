export type Role = 'user' | 'assistant'

export interface DocumentRecord {
  upload_id: string
  document_id: string
  file_name: string
  file_type: string
  chunks_created: number
  chunks_indexed: number
  status: string
  uploaded_at: string
}

export interface Source {
  citation_id: number
  file_name: string
  upload_id: string
  document_id: string
  page_number?: number | null
  page_numbers?: number[]
  section_heading?: string | null
  sections?: string[]
  chunk_id?: string | null
  text: string
  score?: number
  retrieval_methods?: string[]
  cross_encoder_score?: number
  rerank_score?: number
  faiss_score?: number
  bm25_score?: number
}

export interface TracePassage {
  citation_id: number
  file_name: string
  section_heading?: string | null
  page_number?: number | null
  methods: string[]
  used_in_answer: boolean
  cross_encoder_score?: number
  rerank_score?: number
  faiss_score?: number
  bm25_score?: number
}

export interface RetrievalTrace {
  intent: string
  key_concepts: string[]
  information_requirements: string[]
  facets: string[]
  documents_searched: number
  candidate_k: number
  total_candidates_retrieved: number
  selected_count: number
  retrieval_mode: string
  verification_status: string
  timings: {
    retrieval_ms: number
    generation_ms: number
    total_ms: number
  }
  passages: TracePassage[]
}

export interface AskResponse {
  question: string
  answer: string
  model: string
  grounded: boolean
  generation_status?: string
  answer_method?: string
  verification_status?: string
  fallback_files?: string[]
  skipped_files?: string[]
  missing_subjects?: string[]
  unanswered_parts?: string[]
  retrieved_sources?: Source[]
  answer_verified: boolean
  sources: Source[]
  retrieval_trace?: RetrievalTrace
}

export interface ChatMessage {
  id: string
  role: Role
  content: string
  result?: AskResponse
  createdAt: string
}

export interface ChatSession {
  id: string
  title: string
  messages: ChatMessage[]
  updatedAt: string
}

export interface Settings {
  answer_model: string
  verifier_model?: string
  top_k: number
  chunking: {
    target_words: number
    min_words: number
    max_words: number
    overlap_words: number
  }
}

export interface ModelsResponse {
  models: string[]
  answer_model: string
  verifier_model: string
}

export interface DocumentsResponse {
  total_documents: number
  documents: DocumentRecord[]
}

export interface ApiError extends Error {
  status?: number
}
