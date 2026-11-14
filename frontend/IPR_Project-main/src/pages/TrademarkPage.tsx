import { useCallback, useState } from 'react';
import { AlertCircle, Loader2, ServerCog, ServerOff } from 'lucide-react';
import type {
  TrademarkAnalysisResponse,
  TrademarkFormValues,
  TrademarkSummary,
} from '@/types';
import {
  analyzeTrademark,
  ApiError,
  isBackendConfigured,
  getBackendBaseUrl,
  summarizeResults,
} from '@/services/api';
import { TrademarkForm } from '@/components/TrademarkForm';
import { ResultsTable } from '@/components/ResultsTable';
import { SummaryCards } from '@/components/SummaryCards';
import { DisclaimerNotice } from '@/components/DisclaimerNotice';

type Status = 'idle' | 'loading' | 'success' | 'error';

export function TrademarkPage() {
  const [status, setStatus] = useState<Status>('idle');
  const [response, setResponse] = useState<TrademarkAnalysisResponse | null>(null);
  const [summary, setSummary] = useState<TrademarkSummary | null>(null);
  const [queryValues, setQueryValues] = useState<TrademarkFormValues | null>(null);
  const [error, setError] = useState<string | null>(null);
  const backendReady = isBackendConfigured();

  const run = useCallback(async (values: TrademarkFormValues) => {
    setStatus('loading');
    setError(null);
    setQueryValues(values);
    try {
      const res = await analyzeTrademark(values);
      setResponse(res);
      setSummary(summarizeResults(res.results));
      setStatus('success');
    } catch (err) {
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError('An unexpected error occurred while running the analysis.');
      }
      setStatus('error');
    }
  }, []);

  const reset = useCallback(() => {
    setStatus('idle');
    setResponse(null);
    setSummary(null);
    setQueryValues(null);
    setError(null);
  }, []);

  return (
    <div className="space-y-6 animate-fade-in-up">
      <div>
        <h1 className="text-2xl font-bold text-navy-900">Trademark Analysis</h1>
        <p className="mt-1 text-slate-600">
          Detect potential trademark conflicts using multi-signal ML similarity
          and get explainable risk scores from your local analyzer.
        </p>
      </div>

      {/* Backend readiness indicator */}
      <div
        className={`rounded-lg border px-4 py-2.5 flex items-center gap-2 text-sm ${
          backendReady
            ? 'border-emerald-200 bg-emerald-50 text-emerald-800'
            : 'border-slate-200 bg-slate-50 text-slate-600'
        }`}
      >
        {backendReady ? (
          <>
            <ServerCog className="h-4 w-4" />
            Connected to FastAPI backend at{' '}
            <code className="font-mono text-xs bg-white px-1 rounded">
              {getBackendBaseUrl()}
            </code>{' '}
            -- live results will be shown.
          </>
        ) : (
          <>
            <ServerOff className="h-4 w-4" />
            FastAPI backend not configured. Set{' '}
            <code className="font-mono text-xs bg-white px-1 rounded">
              VITE_API_BASE_URL
            </code>{' '}
            to connect your Python pipeline.
          </>
        )}
      </div>

      <TrademarkForm
        loading={status === 'loading'}
        onSubmit={run}
        onReset={reset}
        hasResults={response !== null || status === 'error'}
      />

      {status === 'loading' && (
        <div className="rounded-xl border border-slate-200 bg-white p-10 shadow-sm flex flex-col items-center justify-center text-center">
          <Loader2 className="h-8 w-8 text-blue-600 animate-spin" />
          <p className="mt-3 font-medium text-navy-900">
            Running similarity analysisâ€¦
          </p>
          <p className="text-sm text-slate-500 mt-1">
            Sending the candidate mark to the FastAPI analyzer and scoring
            against the registered-mark corpus.
          </p>
        </div>
      )}

      {status === 'error' && error && (
        <div className="rounded-xl border border-red-200 bg-red-50 p-5 flex items-start gap-3">
          <AlertCircle className="h-5 w-5 text-red-600 shrink-0 mt-0.5" />
          <div>
            <p className="font-medium text-red-900">
              Analysis could not be completed
            </p>
            <p className="text-sm text-red-700 mt-1">{error}</p>
            <button
              onClick={reset}
              className="mt-3 text-sm font-medium text-red-700 underline underline-offset-2 hover:text-red-900"
            >
              Dismiss and try again
            </button>
          </div>
        </div>
      )}

      {status === 'success' && response && summary && (
        <div className="space-y-6">
          {response.notice && (
            <div className="rounded-lg border border-blue-200 bg-blue-50 px-4 py-2.5 text-sm text-blue-800">
              {response.notice}
            </div>
          )}

          {response.warnings.length > 0 && (
            <div className="rounded-lg border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
              <ul className="list-disc space-y-1 pl-5">
                {response.warnings.map((warning, index) => (
                  <li key={`${index}-${warning}`}>{warning}</li>
                ))}
              </ul>
            </div>
          )}

          <SummaryCards summary={summary} />

          {response.results.length > 0 ? (
            <div>
              <h2 className="text-lg font-semibold text-navy-900 mb-3">
                Similar Trademarks ({response.results.length})
              </h2>
              <ResultsTable results={response.results} />
            </div>
          ) : (
            <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center">
              <p className="font-medium text-navy-900">No matches returned</p>
              <p className="text-sm text-slate-500 mt-1">
                The analyzer returned zero results for this query. Try a
                different mark, description, or Nice Class.
              </p>
            </div>
          )}

          {/* AI explanation â€” not yet connected */}
          <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 p-5">
            <h3 className="font-semibold text-navy-900">AI Explanation</h3>
            {response.ai_explanation ? (
              <div className="mt-2 whitespace-pre-wrap text-sm leading-6 text-slate-700">
                {response.ai_explanation}
              </div>
            ) : (
              <p className="mt-1 text-sm text-slate-500">
                No AI explanation was returned for this analysis.
              </p>
            )}
          </div>

          {/* Recommendations â€” not yet connected */}
          <div className="rounded-xl border border-dashed border-slate-300 bg-slate-50 p-5">
            <h3 className="font-semibold text-navy-900">
              Alternative Trademark Recommendations
            </h3>
            {response.alternatives.length > 0 ? (
              <ul className="mt-3 space-y-3">
                {response.alternatives.map((item, index) => (
                  <li key={`${item.name}-${index}`} className="rounded-lg border border-slate-200 bg-white p-3">
                    <div className="font-medium text-navy-900">{item.name}</div>
                    <p className="mt-1 text-sm text-slate-600">{item.reason}</p>
                    <p className="mt-2 text-xs text-slate-500">
                      Closest existing mark: {item.best_match} · Similarity: {item.closest_match_similarity.toFixed(4)} · Closest mark ML classification: {item.closest_match_ml_classification}
                    </p>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="mt-1 text-sm text-slate-500">
                No alternative names were returned for this analysis.
              </p>
            )}
          </div>

          <DisclaimerNotice />

          <p className="text-xs text-slate-400">
            Source: {response.source} Â· {response.count} result
            {response.count === 1 ? '' : 's'} Â·
            {queryValues
              ? ` Query: "${queryValues.name}" Â· Class ${queryValues.niceClass} Â·`
              : ''}{' '}
            Generated at {new Date().toLocaleString()}
          </p>
        </div>
      )}

      {status === 'idle' && (
        <div className="rounded-xl border border-dashed border-slate-300 bg-white p-10 text-center">
          <p className="text-slate-500">
            Enter a trademark above and run the analysis to see ranked
            similarity results from your FastAPI analyzer.
          </p>
        </div>
      )}
    </div>
  );
}
