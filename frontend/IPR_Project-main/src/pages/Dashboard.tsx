import {
  Scale,
  Search,
  PenTool,
  ArrowRight,
  Workflow,
  Target,
  GitBranch,
  Cpu,
  FileSearch,
  ListChecks,
  Sparkles,
} from 'lucide-react';
import type { Page } from '@/types';
import { DisclaimerNotice } from '@/components/DisclaimerNotice';

interface DashboardProps {
  onNavigate: (page: Page) => void;
}

const MODULES: {
  id: Page;
  title: string;
  desc: string;
  icon: typeof Scale;
  status: 'active' | 'pending';
}[] = [
  {
    id: 'trademark',
    title: 'Trademark Analysis',
    desc: 'ML-powered similarity detection across lexical, semantic, phonetic, and Nice Class signals.',
    icon: Scale,
    status: 'active',
  },
  {
    id: 'patent',
    title: 'Patent Search',
    desc: 'Semantic patent retrieval and novelty assessment against prior art.',
    icon: Search,
    status: 'pending',
  },
  {
    id: 'design',
    title: 'Industrial Design',
    desc: 'Visual and class-based comparison for registered industrial designs.',
    icon: PenTool,
    status: 'pending',
  },
];

const WORKFLOW = [
  { icon: FileSearch, title: 'Input', desc: 'Capture mark text, goods/services, and Nice Class.' },
  { icon: Cpu, title: 'Feature Extraction', desc: 'TF-IDF vectors, sentence embeddings, Soundex, n-grams.' },
  { icon: GitBranch, title: 'Similarity Fusion', desc: 'Weighted multi-signal scoring across candidate corpus.' },
  { icon: ListChecks, title: 'Conflict Ranking', desc: 'Top-10 ranked matches with risk categorization.' },
  { icon: Sparkles, title: 'Explanation & Recs', desc: 'AI explanation panel and alternative mark suggestions.' },
];

export function Dashboard({ onNavigate }: DashboardProps) {
  return (
    <div className="space-y-8 animate-fade-in-up">
      {/* Hero */}
      <section className="rounded-2xl bg-gradient-to-br from-navy-900 via-navy-800 to-navy-700 text-white p-8 lg:p-10 shadow-xl overflow-hidden relative">
        <div className="absolute -right-16 -top-16 h-64 w-64 rounded-full bg-blue-500/10 blur-3xl" />
        <div className="absolute right-32 bottom-0 h-40 w-40 rounded-full bg-blue-400/10 blur-2xl" />
        <div className="relative">
          <span className="inline-flex items-center gap-2 rounded-full bg-white/10 px-3 py-1 text-xs font-medium text-blue-200 ring-1 ring-white/15">
            Academic Prototype · ML-Based
          </span>
          <h1 className="mt-4 text-3xl lg:text-4xl font-bold tracking-tight leading-tight">
            IPR Insight
          </h1>
          <p className="mt-2 text-lg text-slate-200 max-w-2xl leading-relaxed">
            Machine Learning-Based IPR Conflict Detection and Recommendation
            System — a decision-support prototype that surfaces potential
            intellectual property conflicts and recommends safer alternatives.
          </p>
          <div className="mt-6 flex flex-wrap gap-3">
            <button
              onClick={() => onNavigate('trademark')}
              className="inline-flex items-center gap-2 rounded-lg bg-blue-600 hover:bg-blue-500 px-5 py-2.5 text-sm font-semibold transition-colors"
            >
              Launch Trademark Analysis
              <ArrowRight className="h-4 w-4" />
            </button>
            <button
              onClick={() => onNavigate('about')}
              className="inline-flex items-center rounded-lg bg-white/10 hover:bg-white/15 px-5 py-2.5 text-sm font-semibold ring-1 ring-white/15 transition-colors"
            >
              About the Project
            </button>
          </div>
        </div>
      </section>

      <DisclaimerNotice />

      {/* Purpose */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <Target className="h-6 w-6 text-blue-600" />
          <h2 className="mt-3 font-semibold text-navy-900">Project Purpose</h2>
          <p className="mt-2 text-sm text-slate-600 leading-relaxed">
            Reduce the risk of registering conflicting intellectual property by
            surfacing similar existing marks, patents, and designs before filing.
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <Workflow className="h-6 w-6 text-blue-600" />
          <h2 className="mt-3 font-semibold text-navy-900">Analysis Approach</h2>
          <p className="mt-2 text-sm text-slate-600 leading-relaxed">
            A fusion of TF-IDF lexical matching, semantic embeddings, fuzzy and
            phonetic similarity, and Nice Class alignment — combined into a
            ranked, explainable risk score.
          </p>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <Sparkles className="h-6 w-6 text-blue-600" />
          <h2 className="mt-3 font-semibold text-navy-900">Recommendations</h2>
          <p className="mt-2 text-sm text-slate-600 leading-relaxed">
            For each analysis, the system proposes alternative marks engineered
            to lower phonetic and lexical overlap with the closest conflicts.
          </p>
        </div>
      </section>

      {/* Modules */}
      <section>
        <h2 className="text-lg font-semibold text-navy-900 mb-4">Available Modules</h2>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
          {MODULES.map((m) => {
            const Icon = m.icon;
            return (
              <button
                key={m.id}
                onClick={() => onNavigate(m.id)}
                className="group text-left rounded-xl border border-slate-200 bg-white p-6 shadow-sm hover:shadow-md hover:border-blue-300 transition-all"
              >
                <div className="flex items-center justify-between">
                  <div className="h-11 w-11 rounded-lg bg-navy-900 flex items-center justify-center">
                    <Icon className="h-5 w-5 text-white" />
                  </div>
                  {m.status === 'active' ? (
                    <span className="rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200 px-2.5 py-0.5 text-xs font-semibold">
                      Available
                    </span>
                  ) : (
                    <span className="rounded-full bg-slate-100 text-slate-500 border border-slate-200 px-2.5 py-0.5 text-xs font-semibold">
                      Backend Required
                    </span>
                  )}
                </div>
                <h3 className="mt-4 font-semibold text-navy-900">{m.title}</h3>
                <p className="mt-1.5 text-sm text-slate-600 leading-relaxed">{m.desc}</p>
                <span className="mt-4 inline-flex items-center gap-1 text-sm font-medium text-blue-600 group-hover:gap-2 transition-all">
                  Open module <ArrowRight className="h-4 w-4" />
                </span>
              </button>
            );
          })}
        </div>
      </section>

      {/* Workflow */}
      <section>
        <h2 className="text-lg font-semibold text-navy-900 mb-4">Analysis Workflow</h2>
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <ol className="grid grid-cols-1 md:grid-cols-5 gap-4">
            {WORKFLOW.map((step, i) => {
              const Icon = step.icon;
              return (
                <li key={step.title} className="relative">
                  <div className="flex items-center gap-2">
                    <div className="h-9 w-9 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center shrink-0">
                      <Icon className="h-[18px] w-[18px]" />
                    </div>
                    <span className="text-xs font-bold text-slate-400">0{i + 1}</span>
                  </div>
                  <h3 className="mt-3 text-sm font-semibold text-navy-900">{step.title}</h3>
                  <p className="mt-1 text-xs text-slate-500 leading-relaxed">{step.desc}</p>
                </li>
              );
            })}
          </ol>
        </div>
      </section>
    </div>
  );
}
