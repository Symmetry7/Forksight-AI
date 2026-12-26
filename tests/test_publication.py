"""Check source-only publication, original branding and honest static-site navigation without network/model access."""

from html.parser import HTMLParser
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]


class PageReferences(HTMLParser):
    """Collect actual asset/navigation references from the project-guide HTML."""

    def __init__(self):
        """Create an independent reference list for each document."""
        super().__init__()
        self.references = []

    def handle_starttag(self, tag, attributes):
        """Preserve href/src values so tests can reject broken local links."""
        self.references.extend(value for key, value in attributes if key in {'href', 'src'} and value)


class PublicationTests(unittest.TestCase):
    """Protect the public documentation boundary without touching private datasets or inference jobs."""

    def test_readme_starts_with_supplied_theme_aware_logo(self):
        """Accept the centered wrapper and require supplied theme vectors before the first heading."""
        readme = (ROOT / 'README.md').read_text(encoding='utf-8')
        heading = re.search(r'(?m)^#{1,6}\s|<h[1-6]\b', readme)
        self.assertIsNotNone(heading)
        introduction = readme[:heading.start()]
        self.assertRegex(introduction, r'^<p align="center">\s*<picture>')
        self.assertNotRegex(introduction, r'(?m)^#{1,6} ')
        for suffix in ('Light', 'Dark'):
            path = f'dashboard/public/assets/brand/logos/ForkSight-AI-Horizontal-On-{suffix}.svg'
            self.assertIn(path, introduction)
            self.assertTrue((ROOT / path).is_file())

    def test_new_documentation_links_resolve(self):
        """Validate relative Markdown targets on the published front door and index."""
        for document in (ROOT / 'README.md', ROOT / 'docs' / 'README.md', ROOT / 'THIRD_PARTY_NOTICES.md'):
            for reference in re.findall(r'\]\(([^)]+)\)', document.read_text(encoding='utf-8')):
                if reference.startswith(('https://', 'http://', '#')):
                    continue
                self.assertTrue((document.parent / reference.split('#')[0]).is_file(), reference)

    def test_readme_gallery_keeps_supplied_images_separate_from_model_evidence(self):
        """Require all supplied references and preserve the third-party attribution boundary."""
        readme = (ROOT / 'README.md').read_text(encoding='utf-8')
        credits = (ROOT / 'docs/assets/README.md').read_text(encoding='utf-8')
        for filename in ('warehouse-annotated.jpg', 'warehouse-overview.jpg', 'warehouse-zones-intenseye.jpg'):
            reference = f'docs/assets/references/{filename}'
            self.assertIn(reference, readme)
            self.assertTrue((ROOT / reference).is_file())
            self.assertIn(filename, credits)
        self.assertIn('not outputs or validated results from this project', readme)
        self.assertIn('Intenseye watermark retained', readme)

    def test_static_build_has_resolvable_local_references(self):
        """Build named public assets only and check the website's real links and images."""
        import importlib.util
        specification = importlib.util.spec_from_file_location('project_site', ROOT / 'scripts' / 'build_project_site.py')
        module = importlib.util.module_from_spec(specification)
        specification.loader.exec_module(module)
        output = module.build_site()
        for document in output.glob('*.html'):
            parser = PageReferences()
            parser.feed(document.read_text(encoding='utf-8'))
            for reference in parser.references:
                if reference.startswith(('https://', 'http://', '#')):
                    continue
                self.assertTrue((document.parent / reference).is_file(), f'{document.name}: {reference}')
        self.assertFalse(any(output.rglob('*.pt')))
        self.assertFalse(any(output.rglob('*.mp4')))
        self.assertFalse(any(output.rglob('*.sqlite*')))
        self.assertEqual(len(list((output / 'assets' / 'screenshots').iterdir())), 3)

    def test_site_is_honest_about_hosting_and_detection_misses(self):
        """Do not let a polished project page imply hosted inference or successful forklift detection."""
        overview = (ROOT / 'site' / 'index.html').read_text(encoding='utf-8')
        self.assertIn('not a hosted analyzer', overview)
        self.assertIn('forklift is missed', overview)
        self.assertIn('UNKNOWN', overview)
        self.assertIn('Industrial safety performance is not validated', overview)

    def test_ignore_boundary_covers_private_and_local_files(self):
        """Keep data, weights, video archives, secrets and installed agent code out of Git."""
        ignored = set((ROOT / '.gitignore').read_text(encoding='utf-8').splitlines())
        for entry in ('data/', 'outputs/', 'models/', '*.pt', '*.mp4', '*.zip', '.venv/',
                      '.env', '.agents/', '.codex/', '.aws/', 'node_modules/', '_site/'):
            self.assertIn(entry, ignored)


if __name__ == '__main__':
    unittest.main()
