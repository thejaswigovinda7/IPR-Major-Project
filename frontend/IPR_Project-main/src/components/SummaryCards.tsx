import { Layers, Gauge, TrendingUp, AlertTriangle } from 'lucide-react';
import type { TrademarkSummary } from '@/types';
import { pct } from '@/components/Badges';

interface SummaryCardsProps {
  summary: TrademarkSummary;
}

export function SummaryCards({ summary }: SummaryCardsProps) {
  const cards = [
    {
      label: 'Matches Returned',
      value: (
        <span className="text-2xl font-bold tabular-nums text-navy-900">
          {summary.count}
        </span>
      ),
      icon: Layers,
      accent: 'text-navy-600 bg-navy-50',
    },
    {
      label: 'Max Combined Score',
      value: (
        <span className="text-2xl font-bold tabular-nums text-navy-900">
          {pct(summary.maxCombined)}
        </span>
      ),
      icon: Gauge,
      accent: 'text-blue-600 bg-blue-50',
    },
    {
      label: 'Average Combined',
      value: (
        <span className="text-2xl font-bold tabular-nums text-navy-900">
          {pct(summary.averageCombined)}
        </span>
      ),
      icon: TrendingUp,
      accent: 'text-emerald-600 bg-emerald-50',
    },
    {
      label: 'High-Risk Matches',
      value: (
        <span className="text-2xl font-bold tabular-nums text-navy-900">
          {summary.highRiskCount}
        </span>
      ),
      icon: AlertTriangle,
      accent: 'text-orange-600 bg-orange-50',
    },
  ];

  return (
    <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
      {cards.map((c) => {
        const Icon = c.icon;
        return (
          <div
            key={c.label}
            className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm"
          >
            <div className="flex items-center justify-between">
              <span className="text-xs font-medium text-slate-500">{c.label}</span>
              <span
                className={`h-8 w-8 rounded-lg flex items-center justify-center ${c.accent}`}
              >
                <Icon className="h-4 w-4" />
              </span>
            </div>
            <div className="mt-3 flex items-center h-8">{c.value}</div>
          </div>
        );
      })}
    </div>
  );
}
