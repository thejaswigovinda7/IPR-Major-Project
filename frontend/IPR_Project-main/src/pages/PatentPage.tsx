import { ServerCog, Search, FileText } from 'lucide-react';
import { DisclaimerNotice } from '@/components/DisclaimerNotice';

export function PatentPage() {
  return (
    <div className="space-y-6 animate-fade-in-up">
      <div>
        <h1 className="text-2xl font-bold text-navy-900">Patent Search</h1>
        <p className="mt-1 text-slate-600">
          Semantic patent retrieval and novelty assessment against prior art.
        </p>
      </div>

      <div className="rounded-xl border border-blue-200 bg-blue-50 p-5 flex items-start gap-3">
        <ServerCog className="h-5 w-5 text-blue-600 shrink-0 mt-0.5" />
        <div>
          <p className="font-medium text-blue-900">Backend integration required</p>
          <p className="text-sm text-blue-700 mt-1 leading-relaxed">
            This module's analysis pipeline is not yet connected. Patent search
            and novelty scoring require a FastAPI endpoint backed by a patent
            corpus and embedding index. No demo results are shown here to avoid
            implying functionality that is not implemented.
          </p>
          <p className="text-sm text-blue-700 mt-2">
            To enable, connect a <code className="font-mono text-xs bg-white px-1 rounded">/patent/search</code> endpoint and set{' '}
            <code className="font-mono text-xs bg-white px-1 rounded">VITE_API_BASE_URL</code>.
          </p>
        </div>
      </div>

      {/* Disabled search form to convey intended workflow */}
      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm opacity-70">
        <div className="flex items-center gap-2">
          <Search className="h-5 w-5 text-slate-400" />
          <h2 className="font-semibold text-navy-900">Search Input (preview)</h2>
        </div>
        <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-slate-600">Invention Title</label>
            <input
              disabled
              placeholder="e.g. Lattice-based cryptographic key exchange"
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-400"
            />
          </div>
          <div>
            <label className="block text-sm font-medium text-slate-600">IPC Classification</label>
            <input
              disabled
              placeholder="e.g. H04L 9/30"
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-400"
            />
          </div>
          <div className="md:col-span-2">
            <label className="block text-sm font-medium text-slate-600">Abstract</label>
            <textarea
              disabled
              rows={3}
              placeholder="Paste the invention abstract for semantic prior-art search…"
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-400 resize-y"
            />
          </div>
        </div>
        <button
          disabled
          className="mt-4 inline-flex items-center gap-2 rounded-lg bg-slate-300 px-5 py-2.5 text-sm font-semibold text-slate-500 cursor-not-allowed"
        >
          <Search className="h-4 w-4" /> Search (disabled)
        </button>
      </div>

      <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center">
        <FileText className="h-8 w-8 text-slate-300 mx-auto" />
        <p className="mt-3 text-sm text-slate-500">
          Patent results will appear here once the backend pipeline is connected.
        </p>
      </div>

      <DisclaimerNotice />
    </div>
  );
}
