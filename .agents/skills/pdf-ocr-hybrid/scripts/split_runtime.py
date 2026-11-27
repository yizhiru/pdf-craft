"""Run the original DeepSeek OCR inference settings with decoder layers on two GPUs."""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory

def transfer_layer(layer, device, return_device=None):
    import torch
    layer.to(device)
    old=layer.forward

    @wraps(old)
    def forward(hidden,*args,**kwargs):
        moved_args=tuple(v.to(device) if torch.is_tensor(v) else v for v in args)
        moved_kwargs={k:v.to(device) if torch.is_tensor(v) else v for k,v in kwargs.items()}
        result=old(hidden.to(device),*moved_args,**moved_kwargs)
        if return_device is None:
            return result
        return (result[0].to(return_device), *result[1:])

    layer.forward=forward

@contextmanager
def recognise_on_two_devices(path, default_prompt):
    import torch
    from transformers import AutoModel, AutoTokenizer
    main,decoder=torch.device('cuda:0'),torch.device('cuda:1')
    torch.cuda.set_device(main)
    model=AutoModel.from_pretrained(path,local_files_only=True,trust_remote_code=True,
                                   use_safetensors=True,attn_implementation='eager',
                                   torch_dtype=torch.bfloat16).eval()
    layers=model.model.layers
    model.model.layers=torch.nn.ModuleList(layers[:6])
    model.to(main)
    for idx in range(6,len(layers)):
        transfer_layer(layers[idx],decoder,main if idx==len(layers)-1 else None)
    model.model.layers=layers
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True,trust_remote_code=True)
    print('Loaded two-device runtime',flush=True)
    with TemporaryDirectory() as directory, torch.inference_mode():
        image=Path(directory)/'page.png'

        def recognize(rendered,prompt=default_prompt):
            rendered.save(image)
            return model.infer(tokenizer,prompt=prompt,image_file=str(image),output_path=directory,
                               base_size=1024,image_size=768,crop_mode=True,save_results=False,eval_mode=True)

        yield recognize
