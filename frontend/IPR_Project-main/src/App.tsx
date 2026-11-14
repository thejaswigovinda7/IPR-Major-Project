import { useState } from 'react';
import { Sidebar } from '@/components/Sidebar';
import { MobileNav } from '@/components/MobileNav';
import { Dashboard } from '@/pages/Dashboard';
import { TrademarkPage } from '@/pages/TrademarkPage';
import { PatentPage } from '@/pages/PatentPage';
import { DesignPage } from '@/pages/DesignPage';
import { AboutPage } from '@/pages/AboutPage';
import type { Page } from '@/types';

function App() {
  const [page, setPage] = useState<Page>('dashboard');

  function render() {
    switch (page) {
      case 'dashboard':
        return <Dashboard onNavigate={setPage} />;
      case 'trademark':
        return <TrademarkPage />;
      case 'patent':
        return <PatentPage />;
      case 'design':
        return <DesignPage />;
      case 'about':
        return <AboutPage />;
      default:
        return <Dashboard onNavigate={setPage} />;
    }
  }

  return (
    <div className="min-h-screen bg-slate-100">
      <Sidebar current={page} onNavigate={setPage} />
      <MobileNav current={page} onNavigate={setPage} />
      <main className="md:pl-64 lg:pl-72 min-h-screen">
        <div className="max-w-6xl mx-auto px-4 sm:px-6 lg:px-10 py-6 lg:py-10">
          {render()}
        </div>
      </main>
    </div>
  );
}

export default App;
