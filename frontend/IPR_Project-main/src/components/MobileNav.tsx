import { useState } from 'react';
import { Menu, X, Scale } from 'lucide-react';
import type { Page } from '@/types';

interface MobileNavProps {
  current: Page;
  onNavigate: (page: Page) => void;
}

const LABELS: Record<Page, string> = {
  dashboard: 'Dashboard',
  trademark: 'Trademark Analysis',
  patent: 'Patent Search',
  design: 'Industrial Design',
  about: 'About Project',
};

export function MobileNav({ current, onNavigate }: MobileNavProps) {
  const [open, setOpen] = useState(false);

  const go = (p: Page) => {
    onNavigate(p);
    setOpen(false);
  };

  return (
    <div className="md:hidden sticky top-0 z-40 bg-navy-900 text-white">
      <div className="flex items-center justify-between px-4 h-14">
        <div className="flex items-center gap-2">
          <div className="h-8 w-8 rounded-lg bg-blue-600 flex items-center justify-center">
            <Scale className="h-4 w-4 text-white" />
          </div>
          <span className="font-semibold text-sm">IPR Insight</span>
        </div>
        <button
          onClick={() => setOpen((o) => !o)}
          className="p-2 rounded-md hover:bg-white/10"
          aria-label="Toggle navigation"
        >
          {open ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>
      {open && (
        <div className="px-3 pb-4 space-y-1 border-t border-white/10">
          {(Object.keys(LABELS) as Page[]).map((p) => (
            <button
              key={p}
              onClick={() => go(p)}
              className={`w-full text-left px-3 py-2.5 rounded-lg text-sm font-medium ${
                current === p ? 'bg-blue-600 text-white' : 'text-slate-200 hover:bg-white/10'
              }`}
            >
              {LABELS[p]}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
