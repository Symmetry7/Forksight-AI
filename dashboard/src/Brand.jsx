import React, { createContext, useContext, useEffect, useState } from 'react';
import { Icon } from './components/Shared';

const ThemeContext = createContext(null);

/** Keep the selected appearance outside route/player state so switching themes never remounts analysis or replay. */
export function ThemeProvider({ children }) {
  const [theme, setTheme] = useState(() => document.documentElement.dataset.theme || 'light');
  useEffect(() => {
    const root = document.documentElement;
    root.dataset.theme = theme;
    root.style.colorScheme = theme;
    root.style.backgroundColor = theme === 'dark' ? '#101114' : '#F5F5F2';
    document.querySelector('meta[name="theme-color"]').content = theme === 'dark' ? '#101114' : '#F5F5F2';
  }, [theme]);
  useEffect(() => {
    const preference = window.matchMedia('(prefers-color-scheme: dark)');
    const sync = event => {
      if (event.type === 'storage') {
        if (event.key === 'forksight.theme') setTheme(['light', 'dark'].includes(event.newValue) ? event.newValue : preference.matches ? 'dark' : 'light');
      } else {
        let stored;
        try { stored = localStorage.getItem('forksight.theme'); } catch {}
        if (!['light', 'dark'].includes(stored)) setTheme(preference.matches ? 'dark' : 'light');
      }
    };
    window.addEventListener('storage', sync); preference.addEventListener('change', sync);
    return () => { window.removeEventListener('storage', sync); preference.removeEventListener('change', sync); };
  }, []);
  /** Persist only an explicit appearance choice; the initial OS preference remains automatic until changed. */
  function toggle() {
    const next = theme === 'dark' ? 'light' : 'dark';
    try { localStorage.setItem('forksight.theme', next); } catch {}
    setTheme(next);
  }
  return <ThemeContext.Provider value={{ theme, toggle }}>{children}</ThemeContext.Provider>;
}

/** Use the supplied, unmodified horizontal master and a supplied compact symbol with preserved aspect ratios. */
export function Brand() {
  const { theme } = useContext(ThemeContext);
  return <span className="brand-lockup" role="img" aria-label="ForkSight AI"><img className="brand-wordmark" src={`/assets/brand/logos/ForkSight-AI-Horizontal-On-${theme === 'dark' ? 'Dark' : 'Light'}.svg`} width="946" height="148" alt="" /><img className="brand-symbol" src="/assets/brand/symbols/ForkSight-AI-Symbol-Orange.svg" width="112" height="104" alt="" /></span>;
}

/** Toggle appearance with a native keyboard-operable button and a label naming the resulting theme. */
export function ThemeToggle() {
  const { theme, toggle } = useContext(ThemeContext);
  const label = `Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`;
  return <button className="theme-toggle" type="button" onClick={toggle} aria-label={label} title={label}><Icon name={theme === 'dark' ? 'sun' : 'moon'} /></button>;
}
