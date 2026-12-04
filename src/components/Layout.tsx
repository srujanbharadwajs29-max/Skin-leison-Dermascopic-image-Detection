import { useState, type ReactNode } from 'react';
import { Menu, X } from 'lucide-react';
import type { RouteId } from '../types/api';

interface LayoutProps {
  activeRoute: RouteId;
  onNavigate: (route: RouteId) => void;
  children: ReactNode;
}

const NAV_ITEMS: Array<{ id: RouteId; label: string }> = [
  { id: 'home', label: 'Overview' },
  { id: 'evaluation', label: 'Evaluation' },
  { id: 'how-it-works', label: 'How It Works' },
  { id: 'research', label: 'Research' },
  { id: 'admin', label: 'Admin' },
];

export function Layout({ activeRoute, onNavigate, children }: LayoutProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const handleNav = (route: RouteId) => {
    onNavigate(route);
    setMobileMenuOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-[#0F172A]">
      <a
        href="#main-content"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:rounded-md focus:bg-[#0F172A] focus:px-4 focus:py-2 focus:text-sm focus:font-medium focus:text-white focus:outline-none focus:ring-2 focus:ring-[#0E7490]"
      >
        Skip to main content
      </a>

      {/* Strict 3-Zone Top Bar Contract */}
      <header className="sticky top-0 z-40 border-b border-slate-200 bg-white/95 backdrop-blur-xs">
        <div className="mx-auto flex h-16 max-w-[1200px] items-center justify-between gap-8 px-4 sm:px-6 lg:px-8">
          {/* Zone 1: Single-line wordmark */}
          <button
            type="button"
            onClick={() => handleNav('home')}
            className="text-left font-semibold tracking-tight text-[#0F172A] text-base sm:text-lg whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7490] rounded-sm"
            style={{ fontFamily: 'var(--font-display)' }}
          >
            Calibrated AI Dermoscopy
          </button>

          {/* Zone 2: 5 clean single-line text nav links */}
          <nav
            aria-label="Primary navigation"
            className="hidden md:flex items-center gap-6 text-sm font-medium text-slate-600"
          >
            {NAV_ITEMS.map((item) => {
              const isActive = activeRoute === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => handleNav(item.id)}
                  aria-current={isActive ? 'page' : undefined}
                  className={`py-1 whitespace-nowrap shrink-0 transition-colors duration-150 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7490] rounded-xs ${
                    isActive
                      ? 'text-[#0F172A] underline decoration-[#0E7490] decoration-2 underline-offset-8'
                      : 'text-slate-600 hover:text-[#0F172A] hover:underline hover:decoration-slate-300 hover:underline-offset-8'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Zone 3: 1 primary action (plus mobile menu button on small screens) */}
          <div className="flex items-center gap-2 shrink-0">
            <button
              type="button"
              onClick={() => handleNav('analyze')}
              className={`min-h-[40px] rounded-md px-4 py-2 text-sm font-medium transition-colors duration-150 whitespace-nowrap shrink-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7490] focus-visible:ring-offset-2 ${
                activeRoute === 'analyze'
                  ? 'bg-[#155E75] text-white'
                  : 'bg-[#0E7490] text-white hover:bg-[#155E75]'
              }`}
            >
              Analyze Image
            </button>

            <button
              type="button"
              onClick={() => setMobileMenuOpen((prev) => !prev)}
              aria-expanded={mobileMenuOpen}
              aria-label={mobileMenuOpen ? 'Close navigation menu' : 'Open navigation menu'}
              className="md:hidden inline-flex h-11 w-11 items-center justify-center rounded-md border border-slate-200 text-slate-700 hover:bg-slate-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#0E7490]"
            >
              {mobileMenuOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
            </button>
          </div>
        </div>

        {/* Mobile navigation drawer */}
        {mobileMenuOpen && (
          <nav
            aria-label="Mobile navigation"
            className="md:hidden border-t border-slate-200 bg-white px-4 py-3"
          >
            <div className="flex flex-col gap-1">
              {NAV_ITEMS.map((item) => {
                const isActive = activeRoute === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => handleNav(item.id)}
                    aria-current={isActive ? 'page' : undefined}
                    className={`min-h-[44px] w-full rounded-md px-3 py-2 text-left text-sm font-medium transition-colors ${
                      isActive
                        ? 'bg-slate-100 text-[#0F172A]'
                        : 'text-slate-600 hover:bg-slate-50 hover:text-[#0F172A]'
                    }`}
                  >
                    {item.label}
                  </button>
                );
              })}
            </div>
          </nav>
        )}
      </header>

      <main id="main-content" className="flex-1">
        {children}
      </main>

      <footer className="mt-20 border-t border-slate-200 bg-white">
        <div className="mx-auto max-w-[1200px] px-4 py-10 sm:px-6 lg:px-8">
          <div className="grid grid-cols-1 gap-8 md:grid-cols-3">
            <div className="space-y-2">
              <p className="text-sm font-semibold text-[#0F172A]">
                Calibrated AI Skin Lesion Diagnosis System
              </p>
              <p className="text-xs leading-relaxed text-slate-600">
                Maharaja Institute of Technology Mysore · Department of Computer Science and
                Engineering (Artificial Intelligence) · 5th Semester · Academic Year 2026–2027.
              </p>
            </div>
            <div className="space-y-2">
              <p className="text-sm font-semibold text-[#0F172A]">Project Team 27</p>
              <p className="text-xs leading-relaxed text-slate-600">
                Vikas H Y (4MH24CA058) · Srujan Bharadwaj S (4MH24CA052)
                <br />
                Project Guide: Prof. Saritha D
              </p>
            </div>
            <div className="space-y-2">
              <p className="text-sm font-semibold text-[#0F172A]">Navigation</p>
              <div className="flex flex-wrap gap-x-5 gap-y-2 text-xs text-slate-600">
                <button
                  type="button"
                  onClick={() => handleNav('analyze')}
                  className="hover:text-[#0F172A] underline-offset-4 hover:underline"
                >
                  Image Analysis
                </button>
                <button
                  type="button"
                  onClick={() => handleNav('evaluation')}
                  className="hover:text-[#0F172A] underline-offset-4 hover:underline"
                >
                  Model Evaluation
                </button>
                <button
                  type="button"
                  onClick={() => handleNav('how-it-works')}
                  className="hover:text-[#0F172A] underline-offset-4 hover:underline"
                >
                  Methodology
                </button>
                <button
                  type="button"
                  onClick={() => handleNav('research')}
                  className="hover:text-[#0F172A] underline-offset-4 hover:underline"
                >
                  Academic Dossier
                </button>
                <button
                  type="button"
                  onClick={() => handleNav('admin')}
                  className="hover:text-[#0F172A] underline-offset-4 hover:underline"
                >
                  Admin
                </button>
              </div>
            </div>
          </div>
          <div className="mt-8 border-t border-slate-200 pt-6 text-xs text-slate-500">
            Academic research and screening-support prototype only. Not clinically approved for
            medical diagnosis. Uploaded images are processed in memory and not retained by default.
          </div>
        </div>
      </footer>
    </div>
  );
}
