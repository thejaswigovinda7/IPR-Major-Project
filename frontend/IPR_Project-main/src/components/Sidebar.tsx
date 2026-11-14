import { LayoutDashboard, Scale, Search, PenTool, Info } from 'lucide-react';
import type { Page } from '@/types';

interface NavItem {
  id: Page;
  label: string;
  icon: typeof LayoutDashboard;
}

const NAV: NavItem[] = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'trademark', label: 'Trademark Analysis', icon: Scale },
  { id: 'patent', label: 'Patent Search', icon: Search },
  { id: 'design', label: 'Industrial Design', icon: PenTool },
  { id: 'about', label: 'About Project', icon: Info },
];

interface SidebarProps {
  current: Page;
  onNavigate: (page: Page) => void;
}

export function Sidebar({ current, onNavigate }: SidebarProps) {
  return (
    <aside className="hidden md:flex md:w-64 lg:w-72 flex-col fixed inset-y-0 left-0 bg-navy-900 text-slate-100 z-30">
      <div className="px-6 py-6 border-b border-white/10">
        <div className="flex items-center gap-3">
          <div className="h-10 w-10 rounded-xl bg-gradient-to-br from-blue-500 to-blue-600 flex items-center justify-center shadow-lg shadow-blue-900/30">
            <Scale className="h-5 w-5 text-white" />
          </div>
          <div className="leading-tight">
            <p className="font-semibold text-base tracking-tight">IPR Insight</p>
            <p className="text-[11px] text-slate-400">Conflict Detection System</p>
          </div>
        </div>
      </div>

      <nav className="flex-1 px-3 py-5 space-y-1 overflow-y-auto scrollbar-thin">
        {NAV.map((item) => {
          const active = current === item.id;
          const Icon = item.icon;
          return (
            <button
              key={item.id}
              onClick={() => onNavigate(item.id)}
              className={`w-full flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all duration-150 ${
                active
                  ? 'bg-blue-600/90 text-white shadow-sm'
                  : 'text-slate-300 hover:bg-white/5 hover:text-white'
              }`}
            >
              <Icon className="h-[18px] w-[18px] shrink-0" />
              <span className="truncate">{item.label}</span>
            </button>
          );
        })}
      </nav>

      <div className="px-4 py-4 border-t border-white/10">
        <div className="rounded-lg bg-white/5 px-3 py-3">
          <p className="text-[11px] font-semibold text-amber-300 uppercase tracking-wide">
            Prototype Notice
          </p>
          <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
            Academic prototype. Not legal advice.
          </p>
        </div>
      </div>
    </aside>
  );
}
