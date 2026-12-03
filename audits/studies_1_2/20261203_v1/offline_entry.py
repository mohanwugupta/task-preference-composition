"""Inspected offline verification entry points only. Block sockets and API clients."""
import sys,os,runpy,socket,json,atexit,builtins
from pathlib import Path
allowed={'publication','publication.full_consequence','experiments.information_seeking.main_verify'}
module=sys.argv[1];destination=Path(sys.argv[2]);arguments=sys.argv[3:]
assert module in allowed
state=dict(module=module,cwd=os.getcwd(),network_attempts=0,client_construction_attempts=0)
def blocked_network(*args,**kwargs):
 state['network_attempts']+=1;raise PermissionError('Audit is offline: socket access forbidden')
socket.socket.connect=blocked_network;socket.socket.connect_ex=blocked_network;socket.create_connection=blocked_network
original_import=builtins.__import__
def guarded_import(name,*args,**kwargs):
 result=original_import(name,*args,**kwargs)
 if name=='openai' and name in sys.modules:
  def blocked_client(*a,**k):
   state['client_construction_attempts']+=1;raise PermissionError('Audit forbids API client construction')
  for key in ['OpenAI','AsyncOpenAI','AzureOpenAI','AsyncAzureOpenAI']:setattr(sys.modules[name],key,blocked_client)
 return result
builtins.__import__=guarded_import
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
atexit.register(lambda:destination.write_text(json.dumps(state,indent=2)+'\n'))
sys.path.insert(0,os.getcwd());sys.argv=[module,*arguments]
runpy.run_module(module,run_name='__main__')
