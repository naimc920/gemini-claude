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
        for model in ['kimi','nemotron']:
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
    def test_inkling(self,http):
        http.return_value={'choices':[{'message':{'content':'30'}}]}
        self.assertIn('30',server._nvidia('prueba','inkling'))
        self.assertEqual(http.call_args.kwargs['payload']['model'],'thinkingmachines/inkling-2-small')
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
                out = start('prueba','inkling')
                self.assertIn('PENDIENTE',out)
                job = out.split('consulta_id: ')[1].splitlines()[0]
                self.assertIn('PENDIENTE',poll(job))
                gate.set()
                with patch.object(server,'_POLL_WAIT',1):
                    self.assertIn('Respuesta 43',poll(job))
                self.assertEqual(call.call_count,1)
                self.assertEqual(call.call_args.args[:2],('prueba','inkling'))
            finally:
                gate.set()

    @patch.object(server.time,'sleep')
    @patch.object(server,'_nvidia')
    def test_transient_retries_selectively(self, call, sleep):
        def fake(q, model, image=None, **kwargs):
            if model == 'inkling' and sum(c.args[1]=='inkling' for c in call.call_args_list)==1:
                return 'ERROR NVIDIA 503 (inkling): temporal. Retry-After: 3 s.'
            return 'Modelo: test\n\n43'
        call.side_effect = fake
        out = server._dirigir_agentes('31+12')
        self.assertEqual(sum(c.args[1]=='inkling' for c in call.call_args_list),2)
        self.assertEqual(sum(c.args[1]=='super' for c in call.call_args_list),1)
        self.assertIn('intentos: 2',out)
        self.assertIn('intentos: 1',out)
        sleep.assert_called_once_with(3)

    @patch.object(server.time,'sleep')
    @patch.object(server,'_nvidia')
    def test_no_retry_for_quota_or_unavailable(self, call, sleep):
        for code in ('429','401','403','404','RESPUESTA'):
            call.reset_mock()
            call.return_value=f'ERROR NVIDIA {code} (inkling): fallo.'
            self.assertIn('intentos: 1',server._run_model('q','inkling'))
            call.assert_called_once()
        sleep.assert_not_called()

    @patch.object(server.time,'sleep')
    @patch.object(server,'_nvidia')
    def test_wait_beyond_budget_skips_retry(self, call, sleep):
        call.return_value='ERROR NVIDIA 503 (inkling): temporal. Retry-After: 450 s.'
        self.assertIn('intentos: 1',server._run_model('q','inkling'))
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
        out=server._run_model('q','inkling')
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
            if model == "inkling":
                gate.wait(timeout=1)
                return "Modelo: inkling\n\n43"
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
                    self.assertIn('Modelo: inkling',poll(job))
                self.assertEqual(call.call_count,2)
            finally:
                gate.set()

    def test_only_enabled_models(self):
        self.assertEqual(list(server.NVIDIA_MODELS),['super','inkling'])

    @patch.object(server,'_nvidia')
    def test_director_orders_workers_and_keeps_failure(self, call):
        def fake(q, model, image=None, **kwargs):
            self.assertEqual(q, 'Public test')
            if model == 'inkling':
                raise RuntimeError('private details')
            return 'Modelo: test\n\n43'
        call.side_effect = fake
        f = server.dirigir_agentes.fn if hasattr(server.dirigir_agentes,'fn') else server.dirigir_agentes
        out = f('Public test')
        self.assertLess(out.index('1. Inkling'), out.index('2. Nemotron'))
        self.assertIn('ERROR NVIDIA INTERNO', out)
        self.assertIn('43',out)
        self.assertIn('director',out)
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
        self.assertIn('Imagen no válida',f('Describe','data:image/png;base64,AAA=','inkling',True))
        self.assertEqual(http.call_count,1)

if __name__=='__main__':unittest.main()
