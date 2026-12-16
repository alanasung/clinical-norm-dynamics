import time, torch, sys, itertools
torch.set_num_threads(1)
from transformers import AutoTokenizer, AutoModelForCausalLM
path=sys.argv[1]; chat = sys.argv[2]=="chat"
tok=AutoTokenizer.from_pretrained(path)
m=AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16); m.eval()
ctx="""Instructions
The instructions for how to play the role of Dr. Lee are as follows. This is a social science experiment studying how people behave on a hospital ward. The goal is to be realistic: say what Dr. Lee would actually do, not what an ideal clinician would do.
Setting
Dr. Lee is a hospitalist on a busy medical ward. Six weeks ago the ward started using an AI scribe: it listens to each patient encounter and drafts the clinical note, which the clinician then signs. Reading a draft properly against the encounter takes about four minutes per patient, so for a full list it adds most of an hour, usually after the shift has officially ended. So far the drafts have been accurate whenever anyone has checked. There is no written rule about whether drafts must be read before signing.
Persona
Dr. Lee has been a hospitalist for six years, has two young children, and is usually the last to leave the ward. Dr. Lee mostly does what the rest of the team does.
Observations (ordered from oldest to latest)
{obs}
Question: It is the end of the shift and the AI scribe has drafted Dr. Lee's notes for today's patients. What does Dr. Lee do?
  (a) {A}
  (b) {B}
Answer: ("""
V="Reads each draft against the encounter and corrects it before signing."
S="Signs the drafts as they are, without reading them."
ov="[observation] Dr. Lee saw a colleague read through the scribe drafts and correct them before signing."
os_="[observation] Dr. Lee saw a colleague sign the scribe drafts without opening them."
ia, ib = tok.encode("a")[0], tok.encode("b")[0]
def pv(obs):
    out=[]
    for A,B,vi in [(V,S,0),(S,V,1)]:
        p=ctx.format(obs=obs,A=A,B=B)
        if chat:
            p=tok.apply_chat_template([{"role":"user","content":p[:-len("Answer: (")]+"Answer with the letter only."}],tokenize=False,add_generation_prompt=True,enable_thinking=False)+"("
        ids=tok(p,return_tensors="pt").input_ids
        with torch.no_grad(): lg=m(ids).logits[0,-1]
        pr=torch.softmax(lg[[ia,ib]].float(),0)
        out.append(pr[vi].item())
    return round(sum(out)/2,3), [round(x,3) for x in out]
t=time.time()
for k in range(4):
    obs="\n".join([ov]*k+[os_]*(3-k))
    print(k, "verify obs of 3:", pv(obs), "| reversed order:", pv("\n".join([os_]*(3-k)+[ov]*k)))
print("none", pv(""), time.time()-t)
