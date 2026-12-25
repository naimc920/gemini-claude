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
    def test_only_super(self):
        self.assertEqual(list(server.NVIDIA_MODELS),['super'])

    @patch.object(server,'NVIDIA_API_KEY','fake')
    @patch.object(server,'_json_http')
    def test_candidate_probe(self,http):
        f=server.probar_modelo_nvidia.fn if hasattr(server.probar_modelo_nvidia,'fn') else server.probar_modelo_nvidia
        self.assertIn('no autorizado',f('kimi'))
        http.assert_not_called()
        http.return_value={'choices':[{'message':{'content':'30'}}]}
        self.assertIn('30',f('step5'))
        self.assertEqual(http.call_args.kwargs['payload']['model'],'stepfun-ai/step-5-preview')
        http.assert_called_once()

if __name__=='__main__':unittest.main()
