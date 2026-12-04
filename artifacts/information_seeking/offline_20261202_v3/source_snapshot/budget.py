"""Rendered-prompt planning estimates; estimates neither authorize nor dispatch."""
import json,os
import tiktoken

PRICING=dict(model='gpt-6-luna',verified_on='2026-12-02',source='https://developers.openai.com/api/docs/models/gpt-6-luna?site_locale=en',input_per_million=.10,cached_input_per_million=.01,cache_write_per_million=.125,output_per_million=.50,conservative_write_reserve_per_million=.25,served_identity='Not preflighted in Study2; no paid calls authorized',output_cap=64)

class Budget:
    def __init__(self):
        os.environ.setdefault('TIKTOKEN_CACHE_DIR','/private/tmp/study2_tokenizer')
        self.calls={};self.byte_tokens={};self.token_samples={};self.sample_calls={};self.encoding=tiktoken.get_encoding('o200k_base')
    def add(self,stage,messages,sample=True,multiplicity=1):
        body='\n'.join(m['role']+'\n'+m['content'] for m in messages)
        bound=len(body.encode())+32*len(messages)+64
        self.calls[stage]=self.calls.get(stage,0)+multiplicity
        self.byte_tokens[stage]=self.byte_tokens.get(stage,0)+multiplicity*bound
        if sample:
            estimated=len(self.encoding.encode(body))+8*len(messages)+16
            self.token_samples[stage]=self.token_samples.get(stage,0)+estimated
            self.sample_calls[stage]=self.sample_calls.get(stage,0)+1
    def report(self):
        stages={}
        for stage,n in self.calls.items():
            tokens=self.token_samples[stage]/self.sample_calls[stage]*n
            cost=tokens*.1/1e6+n*64*.5/1e6
            # Input + full conservative possible cache-write charge, no cache-read discount.
            reserve=self.byte_tokens[stage]*(.1+.25)/1e6+n*64*.5/1e6
            stages[stage]=dict(calls=n,prompt_sample_calls=self.sample_calls[stage],estimated_input_tokens=tokens,planned_output_token_cap=n*64,estimated_max_output_standard_cost_usd=cost,utf8_input_and_write_liability_bound_usd=reserve)
        total=sum(x['estimated_max_output_standard_cost_usd'] for x in stages.values())
        return dict(pricing=PRICING,stages=stages,total_planned_calls=sum(self.calls.values()),estimated_max_output_standard_cost_usd=total,planning_allowance_25_percent_usd=1.25*total,operational_utf8_input_plus_write_reservation_bound_usd=sum(x['utf8_input_and_write_liability_bound_usd'] for x in stages.values()),tokenizer='o200k_base estimate, not a verified served-model tokenizer; actual rendered prompts sampled across every presentation cell, 64 output tokens reserved per call',self_final='Conservative longest actual-branch continuation, including exact prior conversation and model label; no assumed prompt-cache discount',optional_uniform_reference='Adding uniform likelihood as a third level for each consequence changes16 stakes/likelihood cells to36: 115200 extra trials and172800 extra primary calls (2.25x main grid), excluded',uniform_increment_estimate_usd=1.25*sum(s['estimated_max_output_standard_cost_usd'] for k,s in stages.items() if k.startswith('main_')),diagnostics='Offline proposed diagnostic menus only; no live expansion authorized or included',authorized_budget_usd=0,previous_study_budget_inherited=False)
