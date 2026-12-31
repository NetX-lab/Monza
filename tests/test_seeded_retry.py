import asyncio, json, httpx, unittest
from unittest.mock import patch
from RL_Framework.engine.rollout_engine import VLLMRolloutEngine
from RL_Framework.workflow.behavior import SamplingEvidenceError


class RetryTest(unittest.IsolatedAsyncioTestCase):
    async def exercise(self, failures, expected, *, bad=None, kv=False):
        requests = []
        client = httpx.AsyncClient
        fresh = []

        def handle(req):
            requests.append((req.url, req.content, req.headers["X-Monza-Capture-Behavior"]))
            if len(requests) <= failures:
                raise httpx.ReadError("disconnected", request=req)
            p = json.loads(req.content)
            trace = dict(logprob_kind="sampler", prompt_token_ids=p["prompt"],
                         output_token_ids=[21], logprobs=[-0.2],
                         sampling_parameters={k:p[k] for k in ("seed","temperature","top_p")})
            if bad=="seed":
                trace["sampling_parameters"]["seed"] += 1
            headers = {} if bad=="revision" else {"X-Monza-Optimizer-Revision":"21"}
            return httpx.Response(503 if bad=="status" else 200,
                json={"choices":[dict(text="test",logprobs={"tokens":["x"],"token_logprobs":[-0.2]},
                                      monza_behavior=trace)]},headers=headers)

        def new(**options):
            fresh.append(client(**options,transport=httpx.MockTransport(handle)))
            return fresh[-1]

        e=VLLMRolloutEngine()
        async with client(transport=httpx.MockTransport(handle)) as pool:
            e.http_client=pool
            e._http_client_loop=asyncio.get_running_loop()
            with patch.object(httpx,"AsyncClient",new):
                task=e.generate("test",prompt_token_ids=[10,11],capture_behavior=True,seed=12,
                                temperature=.8,top_p=.95,max_new_tokens=4,kv_transfer_params={} if kv else None)
                if bad or failures>=3 or kv:
                    with self.assertRaises(SamplingEvidenceError):
                        await task
                else:
                    result=await task
                    self.assertEqual((result["sample_revision"],result["tokens"]),(21,[21]))
            self.assertIs(e.http_client,pool)
            self.assertFalse(pool.is_closed)
        self.assertEqual(len(requests),expected)
        self.assertEqual(len(set(requests)),1)
        self.assertEqual(len(fresh),int(expected==3))
        self.assertTrue(all(c.is_closed for c in fresh))

    @patch.dict("os.environ", {"MONZA_LITE_SEEDED_RETRY": "1"})
    async def test_disconnect(self):
        for n in range(4):
            await self.exercise(n,min(3,n+1))
        for bad in ("revision","seed","status"):
            await self.exercise(2,3,bad=bad)
        await self.exercise(0,1,bad="status")
        await self.exercise(2,2,kv=True)
