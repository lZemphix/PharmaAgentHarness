"""Offline tests of the demonstration interface; no medical or LLM network calls."""
import json
from types import SimpleNamespace

import pytest
from pharma_agent.config import AppConfig
from pharma_agent.models import AgentRunResult
from pharma_agent.web import clean_case, extract_case, local_url, public_result, Job, WebObserver


def payload():
    return {'patient': {'age': 67, 'sex': 'male'}, 'current_medications': [], 'planned_medications': [{'name': 'Ибупрофен', 'dosage': '200 мг', 'frequency': 'каждый день', 'period': 'неделя'}]}


class FakeLLM:
    def __init__(self, content=None, finish_reason='stop'):
        self.content = content if content is not None else json.dumps(payload(), ensure_ascii=False)
        self.finish_reason = finish_reason
        self.kwargs = None

    def chat_completion(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(content=self.content, finish_reason=self.finish_reason)


def test_natural_language_extraction():
    llm = FakeLLM()
    case = extract_case(llm, {'planned': 'Ибупрофен, 200 мг, каждый день в течение недели'})
    med = case.planned_medications[0]
    assert (med.dosage, med.frequency, med.period, med.route) == ('200 мг', 'каждый день', 'неделя', None)
    assert llm.kwargs['reasoning_mode'] == 'off'
    assert llm.kwargs['use_json_schema'] is False
    assert 'tools' not in llm.kwargs


def test_extraction_truncation_not_accepted():
    with pytest.raises(ValueError, match='не завершила'):
        extract_case(FakeLLM(finish_reason='length'), {'planned': 'Ибупрофен'})


def test_invalid_json_and_empty_drugs():
    with pytest.raises(ValueError, match='Не удалось'):
        extract_case(FakeLLM('invalid'), {'planned': 'Ибупрофен'})
    with pytest.raises(ValueError, match='хотя бы один'):
        extract_case(FakeLLM(), {})


def test_no_simulation_override():
    case = clean_case({**payload(), 'simulation_mode': 'api_unavailable', 'scenario_id': 'anything'})
    assert case.simulation_mode is None and case.scenario_id is None


def test_empty_medication_rejected():
    with pytest.raises(ValueError):
        clean_case({'patient': {}, 'current_medications': [{'name': ' '}]})


def test_local_llm_only():
    local_url(AppConfig())
    with pytest.raises(ValueError):
        local_url(AppConfig(llm_base_url='https://example.org/v1'))


def test_no_raw_telemetry_returned():
    r = AgentRunResult(run_id='x', scenario_id='web_demo', model_id='mock', status='error', raw_model_responses=[{'secret': 'raw'}])
    data = public_result(r)
    assert 'raw_model_responses' not in data and 'llm_calls' not in data
    assert data['status'] == 'error' and data['conclusion'] is None


def test_progress_events():
    job = Job()
    observer = WebObserver(job)
    observer.on_stage_start('planning', 'Планирование')
    observer.on_llm_step('planning', 1, 1, SimpleNamespace(latency_sec=1.2, completion_tokens=100), None)
    assert len(job.snapshot()['events']) == 2
    job.finish(error='mock error')
    assert job.snapshot()['status'] == 'error'
