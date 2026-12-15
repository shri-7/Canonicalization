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
        data = dict(source=1, mode='summary', engine='cloud')
        self.assertEqual(self.client.post(self.path, data=data).status_code, 400)
        submit.assert_not_called()
        owner.assert_not_called()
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
        self.assertNotIn('kaggle', status.text.lower())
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
                self.assertEqual(args[:2], ('--accelerator', 'NvidiaTeslaT4'))
                self.assertEqual(meta['kernel_type'], 'notebook')
                notebook = json.loads((folder/meta['code_file']).read_text())
                self.assertEqual(notebook['metadata']['kernelspec']['name'], 'python3')
                compile(''.join(notebook['cells'][0]['source']), 'rank.py', 'exec')
                return 'Kernel version 1 successfully pushed. See https://www.kaggle.com/code/example/canon-test'
            if command == 'status':
                return 'example/canon-test has status "KernelWorkerStatus.COMPLETE"'
            self.assertEqual(command, 'output')
            (Path(args[args.index('-p')+1])/'canon-result.json').write_text('{"job":"test"}')
            return ''
        with patch('canon.kaggle_batch._cli', side_effect=cli):
            kaggle_batch.submit('example/canon-test', {'job':'test'})
            self.assertEqual(kaggle_batch.check('example/canon-test'),('ready',{'job':'test'}))

    @patch('canon.kaggle_batch.cli_path', return_value='kaggle')
    @patch('canon.kaggle_batch._command')
    def test_account_probe_filters_configuration_and_handles_errors(self, cmd, path):
        config = '- username: Example_account\n- key: never-show-this\n'
        cmd.side_effect = [config, 'resource,used,remaining,total,refreshAt\nGPU,0h,30h,30h,tomorrow']
        self.assertEqual(kaggle_batch._probe(), dict(connected=True, username='example_account',
                         remaining='30h', total='30h', refresh_at='tomorrow'))
        cmd.side_effect = [config, kaggle_batch.BatchError('private error')]
        result = kaggle_batch._probe()
        self.assertNotIn('private error', str(result))
        self.assertFalse(result.get('connected'))
        cmd.side_effect = ['- username: None']
        self.assertIn('Sign in', kaggle_batch._probe()['error'])

    @patch('canon.kaggle_batch._probe', return_value=dict(connected=True, username='example', remaining='3.50h'))
    @patch('canon.kaggle_batch._last_check', None)
    def test_account_check_is_local_cached_and_refreshable(self, probe):
        self.app.testing = False
        url = self.path + 'connection'
        self.assertEqual(self.client.post(url, base_url='https://example.ngrok.app').json, {})
        probe.assert_not_called()
        self.assertEqual(self.client.post(url).json, dict(connected=True, available=True))
        self.assertTrue(self.client.post(url).json['connected'])
        self.assertEqual(probe.call_count, 1)
        probe.return_value['remaining'] = '0.00h'
        self.assertEqual(self.client.post(url, data={'refresh': 'yes'}).json,
                         dict(connected=True, available=False))
        self.assertEqual(probe.call_count, 2)

    @patch('canon.kaggle_batch.owner', return_value='testowner')
    @patch('canon.kaggle_batch.submit')
    @patch('canon.kaggle_batch.check')
    def test_hardware_report_bound_to_matching_run(self, check, submit, owner):
        job = self.client.post(self.path, data=dict(mode='experiment', engine='kaggle', consent='yes')).location
        payload = submit.call_args.args[1]
        result = dict(job=payload['job'], fingerprint=payload['fingerprint'], evaluation=[4, 6], device='cpu')
        check.return_value = 'ready', result
        self.assertIn('on CPU', self.client.post(job+'/check', follow_redirects=True).text)
        result.update(device='cuda', job='other')
        response = self.client.post(job+'/check', data={'hardware':'yes'}, follow_redirects=True)
        self.assertIn('No matching hardware', response.text)
        self.assertNotIn('on a CUDA GPU', response.text)

    def test_reading_copy_has_topic_links_and_no_source_or_page_labels(self):
        job = self.client.post(self.path, data=dict(source=['1', '2'], mode='book')).location
        md = self.client.get(job + '?download=md').text
        pdf = PdfReader(BytesIO(self.client.get(job + '?download=pdf').data))
        text = ' '.join(' '.join(page.extract_text().split()) for page in pdf.pages)
        self.assertIn('Contents', text)
        self.assertEqual(len(pdf.pages[1]['/Annots']), 3)
        self.assertEqual(len(pdf.outline), 3)
        self.assertEqual(md.count('## Retrieval practice'), 1)
        for content in (md, text):
            self.assertIn('Close the textbook and recall its main argument. Check the answer', content)
            self.assertIn('A short self-test', content)
            self.assertIn('Interleaving', content)
            for marker in ('Study strategies', 'Memory workshop', 'SOURCE CANON',
                           'Selected excerpts', 'CHAPTER', '(p.', 'Kaggle', '> '):
                self.assertNotIn(marker, content)
        self.assertIn('p. 1', self.client.get(job).text)

    def test_slide_headings_citations_and_meaningful_numbers(self):
        from canon.editions import _book_sections
        section = dict(title='Pages 11–15', sid=1, points=[
            dict(context='Breadth-first search: • Nodes are visited in layers.',
                 text='• Nodes are visited in layers [12].'),
            dict(context='Breadth-first search: Costs', text='2. A path costs 3.5 units (p. 11).'),
            dict(context='Location', text='The agent stays at [1,2].'),
            dict(context='Duplicate', text='Nodes are visited in layers.'),
            dict(context='Reference', text='Refer to page 4.'),
        ])
        self.assertEqual(_book_sections([section]), [
            dict(title='Breadth-first search', paragraphs=[
                'Nodes are visited in layers. A path costs 3.5 units. The agent stays at [1,2].'])])

    def test_summary_has_no_numbering_or_export_labels(self):
        job = self.client.post(self.path, data=dict(source='1', mode='summary')).location
        pdf = PdfReader(BytesIO(self.client.get(job + '?download=pdf').data))
        self.assertEqual(len(pdf.pages), 1)
        text = pdf.pages[0].extract_text()
        self.assertIn('Spacing', text)
        self.assertNotRegex(text, r'\d|BOOK SUMMARY|Selected excerpts|\(p\.')

    @patch('canon.kaggle_batch.owner', return_value='testowner')
    @patch('canon.kaggle_batch.submit')
    def test_history_excludes_experiments_but_preserves_saved_jobs(self, submit, owner):
        experiment = self.client.post(self.path, data=dict(mode='experiment', engine='kaggle', consent='yes'))
        self.assertEqual(experiment.status_code, 303)
        self.assertIn('Your reading list is empty', self.client.get(self.path).text)
        book = self.client.post(self.path, data=dict(mode='book', source=1))
        history = self.client.get(self.path).text
        self.assertIn(book.location, history)
        self.assertNotIn(experiment.location, history)
        self.assertEqual(self.client.get(experiment.location).status_code, 200)
        self.assertNotIn('Check hardware', self.client.get(book.location).text)
