import { ServerCog, PenTool, Image } from 'lucide-react';
import { DisclaimerNotice } from '@/components/DisclaimerNotice';

export function DesignPage() {
  return (
    <div className="space-y-6 animate-fade-in-up">
      <div>
        <h1 className="text-2xl font-bold text-navy-900">Industrial Design</h1>
        <p className="mt-1 text-slate-600">
          Visual and class-based comparison for registered industrial designs.
        </p>
      </div>

      <div className="rounded-xl border border-blue-200 bg-blue-50 p-5 flex items-start gap-3">
        <ServerCog className="h-5 w-5 text-blue-600 shrink-0 mt-0.5" />
        <div>
          <p className="font-medium text-blue-900">Backend integration required</p>
          <p className="text-sm text-blue-700 mt-1 leading-relaxed">
            This module's analysis pipeline is not yet connected. Industrial
            design comparison requires image feature extraction and a Locarno
            class index served through a FastAPI endpoint. No demo results are
            shown here to avoid implying functionality that is not implemented.
          </p>
          <p className="text-sm text-blue-700 mt-2">
            To enable, connect a <code className="font-mono text-xs bg-white px-1 rounded">/design/search</code> endpoint and set{' '}
            <code className="font-mono text-xs bg-white px-1 rounded">VITE_API_BASE_URL</code>.
          </p>
        </div>
      </div>

      <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm opacity-70">
        <div className="flex items-center gap-2">
          <PenTool className="h-5 w-5 text-slate-400" />
          <h2 className="font-semibold text-navy-900">Search Input (preview)</h2>
        </div>
        <div className="mt-4 grid grid-cols-1 md:grid-cols-2 gap-4">
          <div>
            <label className="block text-sm font-medium text-slate-600">Design Name</label>
            <input
              disabled
              placeholder="e.g. Ergonomic chair shell"
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-400"
            />
          </div>
          <div>
            <label className="block text-sm font-medium text-slate-600">Locarno Class</label>
            <input
              disabled
              placeholder="e.g. 06-01"
              className="mt-1.5 w-full rounded-lg border border-slate-200 bg-slate-50 px-3.5 py-2.5 text-sm text-slate-400"
            />
          </div>
          <div className="md:col-span-2">
            <label className="block text-sm font-medium text-slate-600">Design Image</label>
            <div className="mt-1.5 rounded-lg border border-dashed border-slate-300 bg-slate-50 px-3.5 py-8 text-center text-sm text-slate-400">
              Image upload is disabled until the backend is connected.
            </div>
          </div>
        </div>
        <button
          disabled
          className="mt-4 inline-flex items-center gap-2 rounded-lg bg-slate-300 px-5 py-2.5 text-sm font-semibold text-slate-500 cursor-not-allowed"
        >
          <Image className="h-4 w-4" /> Compare (disabled)
        </button>
      </div>

      <div className="rounded-xl border border-dashed border-slate-300 bg-white p-8 text-center">
        <Image className="h-8 w-8 text-slate-300 mx-auto" />
        <p className="mt-3 text-sm text-slate-500">
          Design comparison results will appear here once the backend pipeline is connected.
        </p>
      </div>

      <DisclaimerNotice />
    </div>
  );
}
