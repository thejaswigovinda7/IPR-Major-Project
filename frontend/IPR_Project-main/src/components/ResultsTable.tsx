import { Fragment, useState } from 'react';
import { ChevronDown, ChevronRight, Info } from 'lucide-react';
import type { TrademarkResult } from '@/types';
import { RiskBadge, ScoreBar, ConfidenceBadge, pct } from '@/components/Badges';

interface ResultsTableProps {
  results: TrademarkResult[];
}

const CLASS_MATCH_STYLES: Record<string, string> = {
  Exact: 'text-red-600 font-semibold',
  exact: 'text-red-600 font-semibold',
  Related: 'text-orange-600 font-medium',
  related: 'text-orange-600 font-medium',
  Different: 'text-emerald-600',
  different: 'text-emerald-600',
};

export function ResultsTable({ results }: ResultsTableProps) {
  const [expanded, setExpanded] = useState<number | null>(null);

  return (
    <div className="rounded-xl border border-slate-200 bg-white shadow-sm overflow-hidden">
      <div className="overflow-x-auto scrollbar-thin">
        <table className="w-full text-sm">
          <thead>
            <tr className="bg-slate-50 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide">
              <th className="px-4 py-3 w-8" />
              <th className="px-3 py-3">Mark</th>
              <th className="px-3 py-3">Status</th>
              <th className="px-3 py-3">Nice Class</th>
              <th className="px-3 py-3">Name Sim.</th>
              <th className="px-3 py-3">Service Sim.</th>
              <th className="px-3 py-3">Combined</th>
              <th className="px-3 py-3">ML Risk</th>
              <th className="px-3 py-3">Confidence</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {results.map((r, i) => {
              const isOpen = expanded === i;
              const classStyle =
                CLASS_MATCH_STYLES[r.class_match] ?? 'text-slate-600';
              return (
                <Fragment key={`${r.trademark_name}-${i}`}>
                  <tr
                    onClick={() => setExpanded(isOpen ? null : i)}
                    className="cursor-pointer hover:bg-blue-50/40 transition-colors"
                  >
                    <td className="px-4 py-3 text-slate-400">
                      {isOpen ? (
                        <ChevronDown className="h-4 w-4" />
                      ) : (
                        <ChevronRight className="h-4 w-4" />
                      )}
                    </td>
                    <td className="px-3 py-3 font-medium text-navy-900">
                      {r.trademark_name}
                    </td>
                    <td className="px-3 py-3">
                      <span className="inline-flex rounded bg-slate-100 px-2 py-0.5 text-xs font-medium text-slate-700">
                        {r.status}
                      </span>
                    </td>
                    <td className="px-3 py-3 text-slate-700">
                      {String(r.nice_class)}
                    </td>
                    <td className="px-3 py-3"><ScoreBar value={r.name_similarity} /></td>
                    <td className="px-3 py-3 text-slate-600 tabular-nums">
                      {pct(r.service_similarity)}
                    </td>
                    <td className="px-3 py-3"><ScoreBar value={r.combined_score} /></td>
                    <td className="px-3 py-3"><RiskBadge label={r.risk_label} /></td>
                    <td className="px-3 py-3"><ConfidenceBadge value={r.ml_confidence} /></td>
                  </tr>
                  {isOpen && (
                    <tr className="bg-slate-50/70">
                      <td colSpan={9} className="px-4 py-4">
                        <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
                          {/* Details */}
                          <div className="rounded-lg border border-slate-200 bg-white p-4">
                            <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                              Match Details
                            </h4>
                            <dl className="mt-3 space-y-2 text-sm">
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">Mark</dt>
                                <dd className="font-medium text-navy-900 text-right">
                                  {r.trademark_name}
                                </dd>
                              </div>
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">Status</dt>
                                <dd className="text-slate-700">{r.status}</dd>
                              </div>
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">Nice Class</dt>
                                <dd className="text-slate-700">{String(r.nice_class)}</dd>
                              </div>
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">Class Match</dt>
                                <dd className={classStyle}>{r.class_match}</dd>
                              </div>
                              {r.description ? (
                                <div className="flex justify-between gap-3">
                                  <dt className="text-slate-500">Goods/Services</dt>
                                  <dd className="text-slate-700 text-right max-w-[260px]">
                                    {r.description}
                                  </dd>
                                </div>
                              ) : null}
                            </dl>
                          </div>

                          {/* Similarity + ML */}
                          <div className="rounded-lg border border-slate-200 bg-white p-4">
                            <h4 className="text-xs font-semibold uppercase tracking-wide text-slate-500">
                              Similarity & ML Signals
                            </h4>
                            <dl className="mt-3 space-y-2 text-sm">
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">Name similarity (fused)</dt>
                                <dd className="text-right"><ScoreBar value={r.name_similarity} /></dd>
                              </div>
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">Name TF-IDF similarity</dt>
                                <dd className="text-slate-700 tabular-nums">
                                  {pct(r.name_tfidf_similarity)}
                                </dd>
                              </div>
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">Name semantic similarity</dt>
                                <dd className="text-slate-700 tabular-nums">
                                  {pct(r.name_semantic_similarity)}
                                </dd>
                              </div>
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">Name fuzzy similarity</dt>
                                <dd className="text-slate-700 tabular-nums">
                                  {pct(r.name_fuzzy_similarity)}
                                </dd>
                              </div>
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">Name phonetic similarity</dt>
                                <dd className="text-slate-700 tabular-nums">
                                  {pct(r.name_phonetic_similarity)}
                                </dd>
                              </div>
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">Service similarity</dt>
                                <dd className="text-slate-700 tabular-nums">
                                  {pct(r.service_similarity)}
                                </dd>
                              </div>
                              <div className="flex justify-between gap-3 pt-1 border-t border-slate-100">
                                <dt className="text-slate-500">Combined score</dt>
                                <dd className="text-right"><ScoreBar value={r.combined_score} /></dd>
                              </div>
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">ML risk label</dt>
                                <dd><RiskBadge label={r.risk_label} /></dd>
                              </div>
                              <div className="flex justify-between gap-3">
                                <dt className="text-slate-500">ML confidence</dt>
                                <dd><ConfidenceBadge value={r.ml_confidence} /></dd>
                              </div>
                            </dl>
                          </div>
                        </div>
                        <p className="mt-3 flex items-center gap-1.5 text-xs text-slate-400">
                          <Info className="h-3.5 w-3.5" />
                          Class match is an indicator, not a percentage. ML confidence reflects model certainty, not legal risk.
                        </p>
                      </td>
                    </tr>
                  )}
                </Fragment>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="px-4 py-3 border-t border-slate-100 bg-slate-50 text-xs text-slate-500">
        Showing {results.length} ranked match{results.length === 1 ? '' : 'es'} from the backend. Click any row to expand signal details.
      </div>
    </div>
  );
}
