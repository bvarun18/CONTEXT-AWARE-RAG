import { useState } from 'react'
import type { RetrievalTrace, Source } from '../types'
import { ChevronDownIcon, LayersIcon, ShieldCheckIcon } from './Icons'

interface RetrievalTraceProps {
  trace: RetrievalTrace
  answerMethod?: string
  sources: Source[]
  fallbackSources?: Source[]
  onOpenSource: (source: Source) => void
}

function formatMs(ms: number): string {
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`
  return `${Math.round(ms)}ms`
}

function statusLabel(status: string, answerMethod?: string): { text: string; tone: string } {
  if (status === 'partial' || status === 'partial_comparison') {
    return { text: 'Partial Evidence', tone: 'excerpt' }
  }
  if (status === 'clarification_needed') {
    return { text: 'Needs Clarification', tone: 'abstained' }
  }
  if (answerMethod === 'source_excerpt') return { text: 'Document Excerpt', tone: 'excerpt' }
  if (status === 'verified') return { text: 'Verified', tone: 'verified' }
  if (status === 'abstained') return { text: 'Abstained', tone: 'abstained' }
  return { text: 'Unverified', tone: 'unverified' }
}

function methodBadge(methods: string[]): { label: string; className: string } {
  const hasDense = methods.includes('dense')
  const hasBm25 = methods.includes('bm25')
  if (hasDense && hasBm25) return { label: 'Hybrid', className: 'method-hybrid' }
  if (hasBm25) return { label: 'BM25', className: 'method-bm25' }
  return { label: 'Dense', className: 'method-dense' }
}

export function RetrievalTracePanel({
  trace,
  answerMethod,
  sources,
  fallbackSources = [],
  onOpenSource,
}: RetrievalTraceProps) {
  const [open, setOpen] = useState(false)
  const badge = statusLabel(trace.verification_status, answerMethod)
  const allSources = [...sources, ...fallbackSources]

  const findSource = (citationId: number) =>
    allSources.find((item) => item.citation_id === citationId)

  const maxScore = Math.max(
    ...trace.passages.map((p) => p.cross_encoder_score ?? p.rerank_score ?? p.faiss_score ?? 0),
    0.001,
  )
  const minScore = Math.min(
    ...trace.passages.map((p) => p.cross_encoder_score ?? p.rerank_score ?? p.faiss_score ?? 0),
    0,
  )
  const scorePercent = (raw?: number) => {
    if (raw === undefined) return 0
    if (maxScore === minScore) return raw > 0 ? 100 : 12
    return Math.max(10, Math.min(100, Math.round(((raw - minScore) / (maxScore - minScore)) * 100)))
  }

  return (
    <div className="trace-card">
      <button
        type="button"
        className="trace-toggle"
        onClick={() => setOpen((value) => !value)}
        aria-expanded={open}
      >
        <span className="trace-toggle-left">
          <LayersIcon size={14} className="trace-icon" />
          <span className="trace-chip">Intent: <b>{trace.intent}</b></span>
          <span className="trace-sep" />
          <span className="trace-chip">
            {trace.total_candidates_retrieved} candidates → <b>{trace.selected_count} selected</b>
          </span>
          <span className="trace-sep" />
          <span className={`trace-status trace-${badge.tone}`}>{badge.text}</span>
          <span className="trace-sep" />
          <span className="trace-time">{formatMs(trace.timings.total_ms)}</span>
        </span>
        <span className={`trace-caret ${open ? 'open' : ''}`}>
          <span>{open ? 'Hide process' : 'How this was retrieved'}</span>
          <ChevronDownIcon size={14} />
        </span>
      </button>

      {open && (
        <div className="trace-body">
          <div className="trace-steps">
            <div className="trace-step">
              <div className="trace-step-num">1</div>
              <div className="trace-step-content">
                <div className="trace-step-title">Query Analysis</div>
                <p className="trace-step-desc">
                  Detected <strong>{trace.intent}</strong> intent across{' '}
                  <strong>{trace.facets.length}</strong> question {trace.facets.length === 1 ? 'part' : 'parts'}.
                </p>
                {trace.key_concepts.length > 0 && (
                  <div className="trace-tags">
                    {trace.key_concepts.map((term) => (
                      <span className="concept-tag" key={term}>{term}</span>
                    ))}
                  </div>
                )}
              </div>
            </div>

            <div className="trace-step">
              <div className="trace-step-num">2</div>
              <div className="trace-step-content">
                <div className="trace-step-title">Hybrid Retrieval</div>
                <p className="trace-step-desc">
                  Searched <strong>{trace.documents_searched}</strong>{' '}
                  {trace.documents_searched === 1 ? 'document' : 'documents'} using{' '}
                  <strong>{trace.retrieval_mode}</strong> (depth <code>top-{trace.candidate_k}</code>) in{' '}
                  <strong>{formatMs(trace.timings.retrieval_ms)}</strong>.
                </p>
              </div>
            </div>

            <div className="trace-step">
              <div className="trace-step-num">3</div>
              <div className="trace-step-content">
                <div className="trace-step-title">
                  Reranked Passages ({trace.passages.length})
                </div>
                {trace.passages.length === 0 ? (
                  <p className="trace-step-desc">No relevant passages were returned for this query.</p>
                ) : (
                  <div className="trace-passages">
                    {trace.passages.map((passage) => {
                      const method = methodBadge(passage.methods)
                      const rawScore = passage.cross_encoder_score ?? passage.rerank_score ?? passage.faiss_score
                      const matched = findSource(passage.citation_id)
                      return (
                        <button
                          type="button"
                          key={passage.citation_id}
                          className={`trace-passage ${passage.used_in_answer ? 'is-cited' : ''}`}
                          onClick={() => matched && onOpenSource(matched)}
                          disabled={!matched}
                        >
                          <div className="trace-passage-head">
                            <span className="trace-cite">[{passage.citation_id}]</span>
                            <strong className="trace-file">{passage.file_name}</strong>
                            {passage.page_number && <span className="trace-page">p. {passage.page_number}</span>}
                            <span className={`method-badge ${method.className}`}>{method.label}</span>
                            {passage.used_in_answer && <span className="cited-badge">Cited</span>}
                          </div>
                          {passage.section_heading && (
                            <div className="trace-section">{passage.section_heading}</div>
                          )}
                          {rawScore !== undefined && (
                            <div className="trace-score-row">
                              <div className="trace-score-bar">
                                <i style={{ width: `${scorePercent(rawScore)}%` }} />
                              </div>
                              <span className="trace-score-val">
                                {passage.cross_encoder_score !== undefined ? 'CE ' : ''}
                                {rawScore.toFixed(2)}
                              </span>
                            </div>
                          )}
                        </button>
                      )
                    })}
                  </div>
                )}
              </div>
            </div>

            <div className="trace-step">
              <div className="trace-step-num">
                <ShieldCheckIcon size={12} />
              </div>
              <div className="trace-step-content">
                <div className="trace-step-title">Generation &amp; Verification</div>
                <p className="trace-step-desc">
                  Status: <strong className={`trace-inline-${badge.tone}`}>{badge.text}</strong> ·{' '}
                  Generation &amp; check took <strong>{formatMs(trace.timings.generation_ms)}</strong> ·{' '}
                  Total <strong>{formatMs(trace.timings.total_ms)}</strong>.
                </p>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
