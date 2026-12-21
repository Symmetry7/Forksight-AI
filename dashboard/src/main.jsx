import React from 'react';
import { createRoot } from 'react-dom/client';
import '@fontsource/inter/latin-400.css';
import '@fontsource/inter/latin-500.css';
import '@fontsource/inter/latin-600.css';
import { App } from './App';
import './style.css';
import { CCTVApp } from './cctv/CCTVApp';
import './cctv/cctv.css';
import { isSimulationWorkspace } from './workspace';
import { ThemeProvider } from './Brand';
import './theme.css';
import './cctv/layout.css';

const researchWorkspace = isSimulationWorkspace(window.location.search);
document.documentElement.dataset.workspace = researchWorkspace ? 'research' : 'cctv';
if (researchWorkspace) {
  document.title = 'ForkSight AI · Simulation and calibration';
}
createRoot(document.getElementById('root')).render(<ThemeProvider>{researchWorkspace ? <App /> : <CCTVApp />}</ThemeProvider>);
