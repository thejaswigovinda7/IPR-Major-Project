import { useState } from 'react';
import { Search, Loader2, RotateCcw } from 'lucide-react';
import type { TrademarkFormValues } from '@/types';

interface TrademarkFormProps {
  loading: boolean;
  onSubmit: (req: TrademarkFormValues) => void;
  onReset: () => void;
  hasResults: boolean;
}

interface FieldErrors {
  name?: string;
  goodsServices?: string;
  niceClass?: string;
}

const NICE_CLASSES = Array.from({ length: 45 }, (_, i) => i + 1);

const EXAMPLES = [
  { name: 'Zentriva', goods: 'Pharmaceutical preparations for pain relief', niceClass: 5 },
  { name: 'NimbusTech', goods: 'Cloud computing and data analytics software', niceClass: 9 },
  { name: 'EverFresh', goods: 'Processed fruit juices and beverages', niceClass: 32 },
];

export function TrademarkForm({ loading, onSubmit, onReset, hasResults }: TrademarkFormProps) {
  const [name, setName] = useState('');
  const [goodsServices, setGoodsServices] = useState('');
  const [niceClass, setNiceClass] = useState<number | ''>('');
  const [errors, setErrors] = useState<FieldErrors>({});

  function validate(): FieldErrors {
    const e: FieldErrors = {};
    const trimmed = name.trim();
    if (!trimmed) e.name = 'Trademark name is required.';
    else if (trimmed.length < 2) e.name = 'Enter at least 2 characters.';
    else if (trimmed.length > 80) e.name = 'Keep the name under 80 characters.';
    else if (!/^[a-zA-Z0-9][a-zA-Z0-9\s\-'.&]*$/.test(trimmed))
      e.name = 'Use letters, numbers, spaces, and basic punctuation only.';

    if (!goodsServices.trim()) e.goodsServices = 'Describe the goods or services.';
    else if (goodsServices.trim().length < 5)
      e.goodsServices = 'Add a clearer description (at least 5 characters).';
    else if (goodsServices.trim().length > 300)
      e.goodsServices = 'Keep the description under 300 characters.';

    if (niceClass === '' || niceClass === null) e.niceClass = 'Select a Nice Class (1-45).';
    else if (niceClass < 1 || niceClass > 45) e.niceClass = 'Nice Class must be between 1 and 45.';

    return e;
  }

  function handleSubmit(ev: React.FormEvent) {
    ev.preventDefault();
    const e = validate();
    setErrors(e);
    if (Object.keys(e).length > 0) return;
    onSubmit({
      name: name.trim(),
      goodsServices: goodsServices.trim(),
      niceClass: Number(niceClass),
    });
  }

  function handleReset() {
    setName('');
    setGoodsServices('');
    setNiceClass('');
    setErrors({});
    onReset();
  }

  function loadExample(idx: number) {
    const ex = EXAMPLES[idx];
    setName(ex.name);
    setGoodsServices(ex.goods);
    setNiceClass(ex.niceClass);
    setErrors({});
  }

  return (
    <form onSubmit={handleSubmit} className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h2 className="font-semibold text-navy-900">Trademark Search Input</h2>
          <p className="text-sm text-slate-500 mt-0.5">
            Enter the candidate mark, its goods/services, and the Nice Classification.
          </p>
        </div>
        {hasResults && (
          <button
            type="button"
            onClick={handleReset}
            className="inline-flex items-center gap-1.5 text-sm font-medium text-slate-600 hover:text-navy-900"
          >
            <RotateCcw className="h-4 w-4" /> Reset
          </button>
        )}
      </div>

      <div className="mt-5 grid grid-cols-1 md:grid-cols-2 gap-5">
        <div className="md:col-span-2">
          <label htmlFor="tm-name" className="block text-sm font-medium text-navy-900">
            Trademark Name <span className="text-red-500">*</span>
          </label>
          <input
            id="tm-name"
            type="text"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder="e.g. Zentriva"
            className={`mt-1.5 w-full rounded-lg border px-3.5 py-2.5 text-sm bg-white outline-none transition ${
              errors.name
                ? 'border-red-300 focus:border-red-500 focus:ring-2 focus:ring-red-100'
                : 'border-slate-300 focus:border-blue-500 focus:ring-2 focus:ring-blue-100'
            }`}
            disabled={loading}
          />
          {errors.name && <p className="mt-1 text-xs text-red-600">{errors.name}</p>}
        </div>

        <div className="md:col-span-2">
          <label htmlFor="tm-goods" className="block text-sm font-medium text-navy-900">
            Goods / Services Description <span className="text-red-500">*</span>
          </label>
          <textarea
            id="tm-goods"
            value={goodsServices}
            onChange={(e) => setGoodsServices(e.target.value)}
            placeholder="Describe the goods or services the mark will cover…"
            rows={3}
            className={`mt-1.5 w-full rounded-lg border px-3.5 py-2.5 text-sm bg-white outline-none transition resize-y ${
              errors.goodsServices
                ? 'border-red-300 focus:border-red-500 focus:ring-2 focus:ring-red-100'
                : 'border-slate-300 focus:border-blue-500 focus:ring-2 focus:ring-blue-100'
            }`}
            disabled={loading}
          />
          <div className="mt-1 flex items-center justify-between">
            {errors.goodsServices ? (
              <p className="text-xs text-red-600">{errors.goodsServices}</p>
            ) : (
              <span />
            )}
            <span className="text-xs text-slate-400">{goodsServices.length}/300</span>
          </div>
        </div>

        <div>
          <label htmlFor="tm-class" className="block text-sm font-medium text-navy-900">
            Nice Class <span className="text-red-500">*</span>
          </label>
          <select
            id="tm-class"
            value={niceClass}
            onChange={(e) => setNiceClass(e.target.value === '' ? '' : Number(e.target.value))}
            className={`mt-1.5 w-full rounded-lg border px-3.5 py-2.5 text-sm bg-white outline-none transition ${
              errors.niceClass
                ? 'border-red-300 focus:border-red-500 focus:ring-2 focus:ring-red-100'
                : 'border-slate-300 focus:border-blue-500 focus:ring-2 focus:ring-blue-100'
            }`}
            disabled={loading}
          >
            <option value="">Select class 1–45…</option>
            {NICE_CLASSES.map((c) => (
              <option key={c} value={c}>
                Class {c}
              </option>
            ))}
          </select>
          {errors.niceClass && <p className="mt-1 text-xs text-red-600">{errors.niceClass}</p>}
        </div>

        <div className="flex items-end">
          <button
            type="submit"
            disabled={loading}
            className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 hover:bg-blue-500 disabled:opacity-60 disabled:cursor-not-allowed px-5 py-2.5 text-sm font-semibold text-white transition-colors"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" /> Analyzing…
              </>
            ) : (
              <>
                <Search className="h-4 w-4" /> Run Analysis
              </>
            )}
          </button>
        </div>
      </div>

      <div className="mt-5 border-t border-slate-100 pt-4">
        <p className="text-xs font-medium text-slate-500 mb-2">Try an example:</p>
        <div className="flex flex-wrap gap-2">
          {EXAMPLES.map((ex, i) => (
            <button
              key={ex.name}
              type="button"
              onClick={() => loadExample(i)}
              disabled={loading}
              className="rounded-full border border-slate-200 bg-slate-50 hover:bg-blue-50 hover:border-blue-200 px-3 py-1 text-xs font-medium text-slate-700 transition disabled:opacity-50"
            >
              {ex.name}
            </button>
          ))}
        </div>
      </div>
    </form>
  );
}
