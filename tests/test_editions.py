"""End-to-end offline tests for book selection and private Kaggle runs."""
from io import BytesIO
import json
from pathlib import Path
from unittest.mock import patch

from pypdf import PdfReader

from canon import kaggle_batch
from canon.db import Passage, add_source, db
from tests.support import Workspace, make_pdf


class EditionTests(Workspace):
    def setUp(self):
        super().setUp()
        self.path = self.sample() + 'editions/'

    def test_only_selected_source_in_reader_exports_and_history(self):
        response = self.client.post(self.path, data={'source': ['1', '1'], 'mode': 'summary'})
        self.assertEqual(response.status_code, 303)
        link = response.location
        html = self.client.get(link).text
        self.assertIn('View source passage', html)
        self.assertIn('p. 2', html)
        pdf = PdfReader(BytesIO(self.client.get(link + '?download=pdf').data))
        for output in [html, self.client.get(link + '?download=md').text,
                       ' '.join(page.extract_text() for page in pdf.pages)]:
            self.assertIn('Spread study sessions', output)
            self.assertNotIn('Interleaving', output)
            self.assertNotIn('Memory workshop', output)
        self.assertIn('Study strategies', self.client.get(self.path).text)
        self.assertEqual(self.client.get(link.replace('/2/', '/1/')).status_code, 404)
        self.client.post('/projects/2/sources/2/delete')
        self.assertEqual(self.client.get(link).status_code, 200)
        self.client.post('/projects/2/sources/1/delete')
        self.assertEqual(self.client.get(link).status_code, 404)

    def test_chapter_order_qualifications_and_back_matter(self):
        data = make_pdf('Contents', 'Preface', '1\nObservation\nClouds increase rainfall in this region.',
                        'Details\nClouds do not increase rainfall in dry conditions.',
                        '2\nEvidence\nA gauge measures precipitation over time.',
                        *([''] * 5), 'Index\nWord list goes here.', 'Extra\nThis text belongs to the index.')
        self.client.post('/projects/1/', data={'books': (BytesIO(data), 'weather.pdf')})
        with self.app.app_context():
            self.assertEqual(db().execute('SELECT count(*) FROM book_summaries').fetchone()[0], 0)
        result = self.client.post('/projects/1/editions/', data=dict(source=3, mode='book'))
        page = self.client.get(result.location)
        self.assertEqual(page.text.count('class="reading-chapter"'), 2)
        for text in ['Clouds increase', 'Clouds do not increase', 'p. 4', 'p. 5']:
            self.assertIn(text, page.text)
        self.assertNotIn('Word list', page.text)
        self.assertNotIn('belongs to the index', page.text)

    def test_no_selection_stale_source_and_cross_project(self):
        for ids, expected in [([],400), (['bad'],400), (['1','999'],404)]:
            self.assertEqual(self.client.post(self.path, data=dict(source=ids, mode='summary')).status_code, expected)
        self.assertEqual(self.client.post('/projects/1/editions/', data=dict(source=1, mode='book')).status_code, 404)

    def test_two_sources_keep_disagreement_separate(self):
        with self.app.app_context(), db() as conn:
            for title, text in [('Trial one', 'Noise improves recall.'), ('Trial two', 'Noise does not improve recall.')]:
                add_source(conn, 1, title=title, digest=title, page_count=1, kind='book',
                           passages=[Passage(1, 'Recall', text)])
        selected = {'source': ['3','4'], 'mode': 'book'}
        result = self.client.post('/projects/1/editions/', data=selected)
        md = self.client.get(result.location+'?download=md').text
        self.assertIn('Noise improves recall', md)
        self.assertIn('Noise does not improve recall', md)
        selected['source'].reverse()
        other = self.client.post('/projects/1/editions/', data=selected)
        self.assertEqual(md, self.client.get(other.location+'?download=md').text)

    @patch('canon.kaggle_batch.owner', return_value='testowner')
    @patch('canon.kaggle_batch.submit')
    @patch('canon.kaggle_batch.check')
    def test_remote_consent_queue_and_safe_import(self, check, submit, owner):
        data = dict(source=1, mode='summary', engine='kaggle')
        self.assertEqual(self.client.post(self.path, data=data).status_code, 400)
        submit.assert_not_called()
        data['consent'] = 'yes'
        job = self.client.post(self.path, data=data).location
        payload = submit.call_args.args[1]
        self.assertNotIn('Study strategies', str(payload))
        self.assertNotIn('recall', str(payload))
        result = dict(job=payload['job'], fingerprint=payload['fingerprint'], picks=[[0],[0]],
                      text='<script>ignore</script>')
        check.side_effect = [('running', None), ('ready', result)]
        status = self.client.post(job + '/check', follow_redirects=True)
        self.assertIn('running', status.text)
        reader = self.client.post(job + '/check', follow_redirects=True)
        self.assertIn('Close the textbook', reader.text)
        self.assertNotIn('ignore</script>', reader.text)
        self.client.post(job + '/check')
        self.assertEqual(check.call_count, 2)

    @patch('canon.kaggle_batch.owner', return_value='testowner')
    @patch('canon.kaggle_batch.submit')
    @patch('canon.kaggle_batch.check')
    def test_incomplete_foreign_or_invalid_picks_fail_closed(self, check, submit, owner):
        for changes in [dict(picks=[[0]]), dict(picks=[[0],[999]]), dict(job='another')]:
            job = self.client.post(self.path, data=dict(source=1, mode='book', engine='kaggle', consent='yes')).location
            payload = submit.call_args.args[1]
            result = dict(job=payload['job'], fingerprint=payload['fingerprint'], picks=[[0],[0]])
            result.update(changes)
            check.return_value = 'ready', result
            self.assertIn('failed', self.client.post(job+'/check',follow_redirects=True).text)
            self.assertEqual(self.client.get(job+'?download=pdf').status_code,409)

    @patch('canon.kaggle_batch.owner', return_value='testowner')
    @patch('canon.kaggle_batch.submit')
    @patch('canon.kaggle_batch.check')
    def test_experiment_no_book_input(self, check, submit, owner):
        job = self.client.post(self.path, data=dict(mode='experiment', engine='kaggle', consent='yes')).location
        payload = submit.call_args.args[1]
        self.assertEqual(len(payload['pairs']), 18)
        self.assertNotIn('groups',payload)
        check.return_value = 'ready', dict(job=payload['job'],fingerprint=payload['fingerprint'],evaluation=[4,6])
        self.assertIn('4 of 6',self.client.post(job+'/check',follow_redirects=True).text)

    def test_kaggle_cli_files_and_status(self):
        def cli(command, *args):
            if command == 'push':
                folder = Path(args[-1])
                meta = json.loads((folder/'kernel-metadata.json').read_text())
                self.assertTrue(meta['is_private'] and meta['enable_gpu'])
                self.assertFalse(meta['enable_internet'])
                compile((folder/'rank.py').read_text(), 'rank.py', 'exec')
                return 'Kernel version 1 successfully pushed. See https://www.kaggle.com/code/example/canon-test'
            if command == 'status':
                return 'example/canon-test has status "KernelWorkerStatus.COMPLETE"'
            self.assertEqual(command, 'output')
            (Path(args[args.index('-p')+1])/'canon-result.json').write_text('{"job":"test"}')
            return ''
        with patch('canon.kaggle_batch._cli', side_effect=cli):
            kaggle_batch.submit('example/canon-test', {'job':'test'})
            self.assertEqual(kaggle_batch.check('example/canon-test'),('ready',{'job':'test'}))
