import torch
import torchvision
import litert_torch as edge

import os
import numpy as np
from tqdm import tqdm
import tensorflow as tf


def torch_to_lite_edge(model, data_loader):
    """
    Converts Torch models to INT8 Quant TFLite/LiteRT models, tests for validity
    
    Uses the TFLite quantizer, calibration is done through inference on one representative dataset (~160 samples from the test set)
    """ 
    model.eval()    
    #example_inputs = (torch.randn(1,3,128,128),)
    img, _ = next(iter(data_loader))
    example_inputs = (img,)
    #nhwc_model = edge.to_channel_last_io(model, args=[0])
    #nhwc_model.eval()
    def representative_dataset():
        for _ in range(100):
            imgs, _ = next(iter(data_loader))
            #yield[imgs.permute(0,2,3,1)]
            yield[imgs]
    
    #nhwc_model(*example_inputs)
    #print("Model Running checked ...")
    
    tfl_converter_flags = {
            'optimizations' : [tf.lite.Optimize.DEFAULT],
            'representative_dataset' : representative_dataset,
            'target_spec.supported_ops' : [tf.lite.OpsSet.TFLITE_BUILTINS_INT8],
            #'target_spec.supported_ops' : [tf.lite.OpsSet.SELECT_TF_OPS],
            'inference_input_type' : tf.uint8,
            'inference_output_type' : tf.int8,
            #"_experimental_disable_per_channel" : True
            }
    fullint_lite_model = edge.convert(model, example_inputs, _ai_edge_converter_flags=tfl_converter_flags, strict_export="strict")
    #torch_output = model(example_input)
    return fullint_lite_model

def test_lite_model(lite_model, test_loader):
   total, correct = 0, 0

   for imgs, labels in tqdm(test_loader):
       outputs = lite_model(imgs)
       total += labels.size(0)
       correct += (np.argmax(outputs, 1) == np.argmax(labels, 1)).sum()
   acc = 100 * correct / total
   return  acc

def mass_convert(model_dir, loader, int_loader):
    filenames = os.listdir(model_dir)
    filenames.sort()
    filenames = filter(lambda x: os.path.splitext(x)[-1] in [".pt", ".pth"], filenames)
    for fname in list(filenames)[16:]:
        print(f"Converting model {fname}...")
        fpath = os.path.join(model_dir, fname)
        model = torch.load(fpath, weights_only=False)
        lite_model = torch_to_lite_edge(model, loader)
        print(f"Evaluating model {fname}")
        print(f"Quantized model accuracy: {test_lite_model(lite_model, int_loader):.2f}")
        lite_model.export(os.path.splitext(fpath)[0] + ".tflite")
