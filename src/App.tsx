import { useEffect, useState } from 'react';
import { Layout } from './components/Layout';
import { AdminPage } from './pages/AdminPage';
import { AnalyzePage } from './pages/AnalyzePage';
import { EvaluationPage } from './pages/EvaluationPage';
import { HomePage } from './pages/HomePage';
import { HowItWorksPage } from './pages/HowItWorksPage';
import { ResearchPage } from './pages/ResearchPage';
import type { RouteId } from './types/api';

const VALID_ROUTES: readonly RouteId[] = [
  'home',
  'analyze',
  'evaluation',
  'how-it-works',
  'research',
  'admin',
];

function routeFromPath(pathname: string): RouteId {
  const cleaned = pathname.replace(/^\/+|\/+$/g, '').toLowerCase();
  if (!cleaned) return 'home';
  if ((VALID_ROUTES as readonly string[]).includes(cleaned)) {
    return cleaned as RouteId;
  }
  return 'home';
}

export default function App() {
  const [activeRoute, setActiveRoute] = useState<RouteId>(() =>
    routeFromPath(window.location.pathname)
  );

  useEffect(() => {
    const onPopState = () => {
      setActiveRoute(routeFromPath(window.location.pathname));
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const navigate = (nextRoute: RouteId) => {
    setActiveRoute(nextRoute);
    const targetPath = nextRoute === 'home' ? '/' : `/${nextRoute}`;
    if (window.location.pathname !== targetPath) {
      window.history.pushState({}, '', targetPath);
    }
  };

  return (
    <Layout activeRoute={activeRoute} onNavigate={navigate}>
      {activeRoute === 'home' && <HomePage onNavigate={navigate} />}
      {activeRoute === 'analyze' && <AnalyzePage onNavigate={navigate} />}
      {activeRoute === 'evaluation' && <EvaluationPage onNavigate={navigate} />}
      {activeRoute === 'how-it-works' && <HowItWorksPage onNavigate={navigate} />}
      {activeRoute === 'research' && <ResearchPage />}
      {activeRoute === 'admin' && <AdminPage />}
    </Layout>
  );
}
