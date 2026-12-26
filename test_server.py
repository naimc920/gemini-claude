import os
import unittest
from unittest.mock import patch
os.environ['MCP_SECRET']='test-secret'
import server

class ServerTests(unittest.TestCase):
    @patch.object(server,'TAVILY_API_KEY','fake')
    @patch.object(server,'_json_http')
    def test_research(self,http):
        http.return_value={'results':[{'title':'Official','url':'https://example.com','content':'Public evidence'}]}
        out=server.investigar_en_internet.fn('Public question') if hasattr(server.investigar_en_internet,'fn') else server.investigar_en_internet('Public question')
        self.assertIn('https://example.com',out)
        self.assertIn('Public evidence',out)
        self.assertNotIn('fake',out)
        http.assert_called_once()
        self.assertEqual(http.call_args.args[0],'https://api.tavily.com/search')
    @patch.object(server,'NVIDIA_API_KEY','fake')
    @patch.object(server,'_json_http')
    def test_super(self,http):
        http.return_value={'choices':[{'message':{'content':'42','reasoning_content':'hidden'}}]}
        out=server._nvidia('17+25')
        self.assertIn('42',out)
        self.assertNotIn('hidden',out)
        self.assertEqual(http.call_args.kwargs['payload']['model'],'nvidia/nemotron-3.5-super-vl-120b-a12b')
        self.assertEqual(http.call_args.kwargs['payload']['messages'][-1]['content'],'17+25')
        self.assertEqual(http.call_args.kwargs['payload']['reasoning_effort'],'low')
        self.assertEqual(http.call_args.kwargs['timeout'],450)
        http.assert_called_once()
    @patch.object(server,'NVIDIA_API_KEY','fake')
    @patch.object(server,'_json_http')
    def test_removed_models(self,http):
        for model in ['kimi','nemotron','inkling']:
            self.assertIn('no válido',server._nvidia('Hola',model))
        http.assert_not_called()
    @patch.object(server,'NVIDIA_API_KEY','fake')
    @patch.object(server,'_json_http')
    def test_error_no_retry(self,http):
        http.side_effect=server.ResearchError('private detail',429)
        out=server._nvidia('Hola')
        self.assertIn('429',out)
        self.assertNotIn('private detail',out)
        http.assert_called_once()
    @patch.object(server,'NVIDIA_API_KEY','fake')
    @patch.object(server,'_json_http')
    def test_super_2(self,http):
        http.return_value={'choices':[{'message':{'content':'30'}}]}
        self.assertIn('30',server._nvidia('prueba','super_2'))
        self.assertEqual(http.call_args.kwargs['payload']['model'],'nvidia/nemotron-3.5-super-vl-120b-a12b')
        self.assertEqual(http.call_args.kwargs['timeout'],450)
        http.assert_called_once()
    def test_pending_job_is_not_resubmitted(self):
        from threading import Event
        gate = Event()
        with patch.object(server, '_POLL_WAIT', 0.001), patch.object(server, '_nvidia') as call:
            def slow(q, model, image=None, **kwargs):
                gate.wait(timeout=1)
                return 'Modelo: test\n\nRespuesta 43'
            call.side_effect = slow
            try:
                start = server.razonar_con_nvidia.fn if hasattr(server.razonar_con_nvidia,'fn') else server.razonar_con_nvidia
                poll = server.consultar_progreso.fn if hasattr(server.consultar_progreso,'fn') else server.consultar_progreso
                out = start('prueba','super_2')
                self.assertIn('PENDIENTE',out)
                job = out.split('consulta_id: ')[1].splitlines()[0]
                self.assertIn('PENDIENTE',poll(job))
                gate.set()
                with patch.object(server,'_POLL_WAIT',1):
                    self.assertIn('Respuesta 43',poll(job))
                self.assertEqual(call.call_count,1)
                self.assertEqual(call.call_args.args[:2],('prueba','super_2'))
            finally:
                gate.set()

    @patch.object(server.time,'sleep')
    @patch.object(server,'_nvidia')
    def test_transient_retries_selectively(self, call, sleep):
        def fake(q, model, image=None, **kwargs):
            if model == 'super_2' and sum(c.args[1]=='super_2' for c in call.call_args_list)==1:
                return 'ERROR NVIDIA 503 (super_2): temporal. Retry-After: 3 s.'
            return 'Modelo: test\n\n43'
        call.side_effect = fake
        out = server._dirigir_agentes('31+12')
        self.assertEqual(sum(c.args[1]=='super_2' for c in call.call_args_list),2)
        self.assertEqual(sum(c.args[1]=='super' for c in call.call_args_list),1)
        self.assertIn('intentos: 2',out)
        self.assertIn('intentos: 1',out)
        sleep.assert_called_once_with(3)

    @patch.object(server.time,'sleep')
    @patch.object(server,'_nvidia')
    def test_no_retry_for_quota_or_unavailable(self, call, sleep):
        for code in ('429','401','403','404','RESPUESTA','LENGTH'):
            call.reset_mock()
            call.return_value=f'ERROR NVIDIA {code} (super_2): fallo.'
            self.assertIn('intentos: 1',server._run_model('q','super_2'))
            call.assert_called_once()
        sleep.assert_not_called()

    @patch.object(server.time,'sleep')
    @patch.object(server,'_nvidia')
    def test_wait_beyond_budget_skips_retry(self, call, sleep):
        call.return_value='ERROR NVIDIA 503 (super_2): temporal. Retry-After: 450 s.'
        self.assertIn('intentos: 1',server._run_model('q','super_2'))
        call.assert_called_once()
        sleep.assert_not_called()

    @patch.object(server,'_nvidia')
    def test_metrics_no_content_or_correctness_claim(self, call):
        call.return_value='Modelo: test\n\nprivate-answer-fixture'
        server._run_model('private-question-fixture','super')
        f=server.estado_agentes.fn if hasattr(server.estado_agentes,'fn') else server.estado_agentes
        data=f()
        self.assertNotIn('private-answer-fixture',data)
        self.assertNotIn('private-question-fixture',data)
        self.assertIn('respuesta recibida no significa contenido correcto',data)
        self.assertIn('respuestas_recibidas',data)
        call.assert_called_once()

    @patch.object(server,'_nvidia')
    def test_exception_is_reported_in_metrics(self, call):
        call.side_effect=RuntimeError('private error details')
        out=server._run_model('q','super_2')
        self.assertIn('estado: INTERNO',out)
        self.assertNotIn('private error details',out)
        f=server.estado_agentes.fn if hasattr(server.estado_agentes,'fn') else server.estado_agentes
        self.assertIn('INTERNO',f())
        call.assert_called_once()

    def test_partial_result_survives_pending(self):
        from threading import Event
        gate = Event()
        fast = Event()
        def fake(q, model, *args, **kwargs):
            if model == "super_2":
                gate.wait(timeout=1)
                return "Modelo: super_2\n\n43"
            fast.set()
            return "Modelo: super\n\n43"
        with patch.object(server,'_nvidia',side_effect=fake) as call, patch.object(server,'_POLL_WAIT',0.01):
            try:
                start=server.dirigir_agentes.fn if hasattr(server.dirigir_agentes,'fn') else server.dirigir_agentes
                poll=server.consultar_progreso.fn if hasattr(server.consultar_progreso,'fn') else server.consultar_progreso
                out=start('31+12')
                job = out.split('consulta_id: ')[1].splitlines()[0]
                self.assertTrue(fast.wait(0.5))
                text=poll(job)
                self.assertIn('PENDIENTE',text)
                self.assertIn('RESULTADOS PARCIALES',text)
                self.assertIn('Modelo: super',text)
                gate.set()
                with patch.object(server,'_POLL_WAIT',1):
                    self.assertIn('Modelo: super_2',poll(job))
                self.assertEqual(call.call_count,2)
            finally:
                gate.set()

    def test_only_enabled_models(self):
        self.assertEqual(list(server.NVIDIA_MODELS),['super','super_2'])

    @patch.object(server,'_nvidia')
    def test_director_orders_workers_and_keeps_failure(self, call):
        def fake(q, model, image=None, **kwargs):
            self.assertIn('Public test', q)
            if model == 'super_2':
                raise RuntimeError('private details')
            return 'Modelo: test\n\n43'
        call.side_effect = fake
        f = server.dirigir_agentes.fn if hasattr(server.dirigir_agentes,'fn') else server.dirigir_agentes
        out = f('Public test')
        self.assertLess(out.index('Nemotron 1'), out.index('Nemotron 2'))
        self.assertIn('ERROR NVIDIA INTERNO', out)
        self.assertIn('43',out)
        self.assertIn('DIRECTOR',out)
        self.assertNotIn('private details',out)
        self.assertEqual(call.call_count,2)

    @patch.object(server,'_json_http')
    def test_spot(self,http):
        http.return_value={'data':{'currency':'USD','amount':'49240.00'}}
        out=server._precio_btc_actual('Precio actual de Bitcoin en USD')
        self.assertIn('49240.00 USD',out)
        self.assertIn('Hora de consulta UTC',out)
        self.assertIn('api.coinbase.com/v2/prices/BTC-USD/spot',out)
        http.assert_called_once()
    @patch.object(server,'_json_http')
    def test_historical_avoids_spot(self,http):
        self.assertIsNone(server._precio_btc_actual('Precio de Bitcoin ayer y hoy'))
        http.assert_not_called()

    @patch.object(server,'NVIDIA_API_KEY','fake')
    @patch.object(server,'_json_http')
    def test_image_shape_and_consent(self,http):
        import base64
        image='data:image/png;base64,'+base64.b64encode(b"\x89PNG\r\n\x1a\nfixture").decode()
        f=server.analizar_imagen_nvidia.fn if hasattr(server.analizar_imagen_nvidia,'fn') else server.analizar_imagen_nvidia
        self.assertIn('autorización',f('Describe',image,'super',False))
        http.assert_not_called()
        http.return_value={'choices':[{'message':{'content':'Red'}}]}
        self.assertIn('Red',f('Describe',image,'super',True))
        self.assertEqual(http.call_args.kwargs['payload']['messages'][-1]['content'][1]['image_url']['url'],image)
        self.assertIn('Imagen no válida',f('Describe','data:image/png;base64,AAA=','super_2',True))
        self.assertEqual(http.call_count,1)

    @patch.object(server,'NVIDIA_API_KEY','fake')
    @patch.object(server,'_json_http')
    def test_duo_split_and_budget(self,http):
        from threading import Barrier
        gate=Barrier(2)
        def fake(*args,**kwargs):
            gate.wait(timeout=2)
            return {'choices':[{'finish_reason':'stop','message':{'content':'correct'}}]}
        http.side_effect=fake
        result=server._dirigir_agentes('p'*310,'TAREA A','TAREA B')
        self.assertIn('Nemotron 1',result)
        self.assertIn('Nemotron 2',result)
        self.assertEqual(http.call_count,2)
        payloads=[call.kwargs['payload'] for call in http.call_args_list]
        self.assertTrue(all(p['max_tokens']==16384 and p['reasoning_effort']=='high' and p['model']==server.NVIDIA_MODELS['super'] for p in payloads))
        prompts=[p['messages'][-1]['content'] for p in payloads]
        self.assertTrue(any('TAREA A' in x and 'TAREA B' not in x for x in prompts))
        self.assertTrue(any('TAREA B' in x and 'TAREA A' not in x for x in prompts))

    @patch.object(server,'NVIDIA_API_KEY','fake')
    @patch.object(server,'_json_http')
    def test_duo_short_budget_preserves_low_reasoning(self,http):
        http.return_value={'choices':[{'finish_reason':'stop','message':{'content':'ok'}}]}
        server._dirigir_agentes('short','task A','task B')
        self.assertEqual(http.call_count,2)
        self.assertTrue(all(c.kwargs['payload']['max_tokens']==16384 and c.kwargs['payload']['reasoning_effort']=='low' for c in http.call_args_list))

    @patch.object(server,'NVIDIA_API_KEY','fake')
    @patch.object(server,'_json_http')
    def test_length_is_not_final(self,http):
        http.return_value={'choices':[{'finish_reason':'length','message':{'content':'partial'}}]}
        result=server._run_model('complex','super')
        self.assertIn('estado: LENGTH',result)
        self.assertNotIn('partial',result)
        http.assert_called_once()

    @patch.object(server,'_nvidia')
    def test_reject_identical_subtasks(self,call):
        f=server.dirigir_agentes.fn if hasattr(server.dirigir_agentes,'fn') else server.dirigir_agentes
        self.assertIn('distintas',f('q','same','same'))
        call.assert_not_called()

if __name__=='__main__':unittest.main()
