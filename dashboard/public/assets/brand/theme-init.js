/** Apply the saved or first-visit OS theme synchronously before styles and application content paint. */
(() => {
  let saved;
  try { saved = localStorage.getItem('forksight.theme'); } catch {}
  const theme = saved === 'light' || saved === 'dark' ? saved : window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light';
  document.documentElement.dataset.theme = theme;
  document.documentElement.style.colorScheme = theme;
  document.documentElement.style.backgroundColor = theme === 'dark' ? '#101114' : '#F5F5F2';
  document.querySelector('meta[name="theme-color"]').content = theme === 'dark' ? '#101114' : '#F5F5F2';
})();
