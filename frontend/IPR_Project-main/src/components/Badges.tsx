import type { RiskLabel } from '@/types';

const RISK_STYLES: Record<RiskLabel, string> = {
  Low: 'bg-emerald-50 text-emerald-700 border-emerald-200',
  Medium: 'bg-blue-50 text-blue-700 border-blue-200',
  High: 'bg-orange-50 text-orange-700 border-orange-200',
};

export function RiskBadge({ label }: { label: RiskLabel }) {
  return (
    <span
      className={`inline-flex items-center rounded-full border px-2.5 py-0.5 text-xs font-semibold ${RISK_STYLES[label]}`}
    >
      {label}
    </span>
  );
}

/** Similarity score as a colored bar + percentage (0–1 range). */
export function ScoreBar({ value }: { value: number }) {
  const pct = Math.round(value * 100);
  const color =
    value >= 0.85
      ? 'bg-red-500'
      : value >= 0.7
        ? 'bg-orange-500'
        : value >= 0.5
          ? 'bg-blue-500'
          : 'bg-emerald-500';
  return (
    <div className="flex items-center gap-2 min-w-[90px]">
      <div className="h-1.5 w-16 rounded-full bg-slate-200 overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs tabular-nums font-medium text-slate-700 w-9 text-right">
        {pct}%
      </span>
    </div>
  );
}

/**
 * ML confidence pill — visually distinct from similarity so it is never
 * mistaken for a similarity score. Rendered in a neutral indigo tone.
 */
export function ConfidenceBadge({ value }: { value: number }) {
  const pct = Math.round(value * 100);
  return (
    <span className="inline-flex items-center rounded-full border border-indigo-200 bg-indigo-50 px-2.5 py-0.5 text-xs font-semibold text-indigo-700">
      {pct}% conf.
    </span>
  );
}

/** Renders a numeric score as a plain percentage string. */
export function pct(value: number): string {
  return `${Math.round(value * 100)}%`;
}
