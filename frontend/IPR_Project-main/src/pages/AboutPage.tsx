import {
  Scale,
  Cpu,
  GitBranch,
  ListChecks,
  Sparkles,
  FlaskConical,
  Layers,
  FileText,
  BookOpen,
} from 'lucide-react';
import { DisclaimerNotice } from '@/components/DisclaimerNotice';

const TECH_SIGNALS = [
  { name: 'TF-IDF', desc: 'Lexical overlap on tokenized goods/services descriptions.' },
  { name: 'Semantic Embeddings', desc: 'Sentence-embedding cosine distance for meaning-level similarity.' },
  { name: 'Fuzzy Matching', desc: 'Normalized Levenshtein edit distance for typographic near-matches.' },
  { name: 'Phonetic (Soundex)', desc: 'Phonetic code comparison to catch sound-alike marks.' },
  { name: 'N-gram Overlap', desc: 'Character bigram overlap as a sub-lexical similarity signal.' },
  { name: 'Nice Class Alignment', desc: 'International classification match weighting (exact / related / different).' },
];

const FUSION_WEIGHTS = [
  { signal: 'TF-IDF', weight: '0.35' },
  { signal: 'Semantic', weight: '0.30' },
  { signal: 'Fuzzy', weight: '0.20' },
  { signal: 'N-gram', weight: '0.10' },
  { signal: 'Phonetic', weight: '0.05' },
];

const PIPELINE = [
  { icon: FileText, title: 'Data Ingestion', desc: 'Trademark records with name, owner, Nice Class, goods/services, status, and jurisdiction.' },
  { icon: Cpu, title: 'Feature Extraction', desc: 'TF-IDF vectors, sentence embeddings, Soundex codes, and n-gram sets computed per record.' },
  { icon: GitBranch, title: 'Multi-Signal Scoring', desc: 'Each candidate pair scored across all signals and fused into an overall similarity score.' },
  { icon: ListChecks, title: 'Ranking & Risk Binning', desc: 'Top-10 ranked matches categorized into Low / Moderate / High / Critical risk bands.' },
  { icon: Sparkles, title: 'Explanation & Recommendations', desc: 'Transparent rationale for each score and alternative marks with reduced overlap.' },
];

export function AboutPage() {
  return (
    <div className="space-y-8 animate-fade-in-up">
      <section className="rounded-2xl bg-gradient-to-br from-navy-900 to-navy-700 text-white p-8 lg:p-10 shadow-xl">
        <div className="flex items-center gap-3">
          <div className="h-11 w-11 rounded-xl bg-blue-600 flex items-center justify-center">
            <Scale className="h-6 w-6 text-white" />
          </div>
          <div>
            <h1 className="text-2xl lg:text-3xl font-bold tracking-tight">About IPR Insight</h1>
            <p className="text-slate-300 text-sm">Machine Learning-Based IPR Conflict Detection & Recommendation System</p>
          </div>
        </div>
        <p className="mt-5 text-slate-200 leading-relaxed max-w-3xl">
          IPR Insight is an academic prototype that applies machine learning to
          detect potential conflicts between a candidate intellectual property
          asset and existing registered marks, patents, and industrial designs.
          It combines multiple similarity signals into a single explainable risk
          score and recommends safer alternatives — supporting faster, better
          pre-filing decisions.
        </p>
      </section>

      <DisclaimerNotice />

      {/* Objective */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2">
          <FlaskConical className="h-5 w-5 text-blue-600" />
          <h2 className="text-lg font-semibold text-navy-900">Project Objective</h2>
        </div>
        <p className="mt-3 text-sm text-slate-600 leading-relaxed">
          To reduce the incidence of conflicting intellectual property
          registrations by providing an automated, explainable pre-filing
          screening tool. The system surfaces the most similar existing marks,
          quantifies conflict risk across complementary signals, and proposes
          alternative names engineered to lower overlap — all while making the
          reasoning behind each score transparent to the user.
        </p>
      </section>

      {/* Signals */}
      <section>
        <h2 className="text-lg font-semibold text-navy-900 mb-4">Similarity Signals</h2>
        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
          {TECH_SIGNALS.map((s) => (
            <div key={s.name} className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm">
              <h3 className="font-semibold text-navy-900 text-sm">{s.name}</h3>
              <p className="mt-1.5 text-sm text-slate-600 leading-relaxed">{s.desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* Fusion weights */}
      <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex items-center gap-2">
          <Layers className="h-5 w-5 text-blue-600" />
          <h2 className="text-lg font-semibold text-navy-900">Score Fusion Weights</h2>
        </div>
        <p className="mt-2 text-sm text-slate-600">
          The overall similarity score is a weighted combination of the individual signals:
        </p>
        <div className="mt-4 space-y-2">
          {FUSION_WEIGHTS.map((f) => (
            <div key={f.signal} className="flex items-center gap-4">
              <span className="w-40 text-sm font-medium text-navy-900">{f.signal}</span>
              <div className="flex-1 h-3 rounded-full bg-slate-100 overflow-hidden">
                <div
                  className="h-full bg-blue-500 rounded-full"
                  style={{ width: `${Number(f.weight) * 100}%` }}
                />
              </div>
              <span className="w-12 text-sm tabular-nums text-slate-600 text-right">{f.weight}</span>
            </div>
          ))}
        </div>
      </section>

      {/* Pipeline */}
      <section>
        <h2 className="text-lg font-semibold text-navy-900 mb-4">Analysis Pipeline</h2>
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <ol className="grid grid-cols-1 md:grid-cols-5 gap-5">
            {PIPELINE.map((step, i) => {
              const Icon = step.icon;
              return (
                <li key={step.title}>
                  <div className="flex items-center gap-2">
                    <div className="h-9 w-9 rounded-lg bg-blue-50 text-blue-600 flex items-center justify-center">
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

      {/* Tech stack */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex items-center gap-2">
            <Cpu className="h-5 w-5 text-blue-600" />
            <h2 className="font-semibold text-navy-900">Frontend Stack</h2>
          </div>
          <ul className="mt-3 space-y-2 text-sm text-slate-600">
            <li>React + Vite + TypeScript</li>
            <li>Tailwind CSS for styling</li>
            <li>Component-based, responsive layout</li>
            <li>Service layer ready for FastAPI integration</li>
            <li>Configurable backend address via VITE_API_BASE_URL</li>
          </ul>
        </div>
        <div className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
          <div className="flex items-center gap-2">
            <BookOpen className="h-5 w-5 text-blue-600" />
            <h2 className="font-semibold text-navy-900">Backend (Planned)</h2>
          </div>
          <ul className="mt-3 space-y-2 text-sm text-slate-600">
            <li>Python FastAPI serving the trademark ML pipeline</li>
            <li>POST /trademark/analyze returning ranked JSON results</li>
            <li>Patent and industrial-design endpoints to follow</li>
            <li>Demo data shown in the frontend until the API is connected</li>
            <li>Demo and live results are never mixed</li>
          </ul>
        </div>
      </section>

      <DisclaimerNotice />
    </div>
  );
}
