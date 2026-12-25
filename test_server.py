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
        http.assert_called_once()
    def test_only_enabled_models(self):
        self.assertEqual(list(server.NVIDIA_MODELS),['super','inkling'])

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
