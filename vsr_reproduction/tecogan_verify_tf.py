"""Run the ORIGINAL TecoGAN TF graph (official .meta + checkpoint) to export weights and reference outputs.

Needs TensorFlow (tested: tensorflow-cpu 2.15 via tf.compat.v1). The shipped
inference graph has a fixed 144x180 input, so reference frames are 144x180 LR
crops. Usage:

  python tecogan_verify_tf.py --checkpoint TecoGAN/TecoGAN --export tecogan_weights.npz \
      --video wild_videos/day.mp4 --reference tecogan_tf_reference.npz

Then ``python tecogan_check.py --weights tecogan_weights.npz --reference tecogan_tf_reference.npz``
compares the PyTorch port with these outputs.
"""
import argparse

import cv2
import numpy as np
import tensorflow as tf


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, help='Checkpoint prefix (…/TecoGAN)')
    p.add_argument('--export', required=True, help='Output .npz with every checkpoint variable')
    p.add_argument('--video', required=True, help='Any video; frames are reduced to LR crops of 144x180')
    p.add_argument('--frames', type=int, default=10)
    p.add_argument('--reference', required=True, help='Output .npz with LR inputs and TF outputs')
    args = p.parse_args()

    reader = tf.train.load_checkpoint(args.checkpoint)
    arrays = {k: reader.get_tensor(k) for k in reader.get_variable_to_shape_map()}
    np.savez(args.export, **arrays)
    print(f'exported {len(arrays)} variables, {sum(a.size for a in arrays.values()) / 1e6:.3f}M parameters')

    tf.compat.v1.disable_eager_execution()
    graph = tf.Graph()
    with graph.as_default():
        saver = tf.compat.v1.train.import_meta_graph(args.checkpoint + '.meta', clear_devices=True)
    for op in graph.get_operations():
        if op.type in ('ResizeBilinear', 'ResizeBicubic', 'MaxPool', 'Conv2DBackpropInput', 'MirrorPad', 'SpaceToDepth'):
            attrs = {k: op.get_attr(k) for k in ('align_corners', 'half_pixel_centers', 'padding', 'mode', 'strides',
                                                  'ksize', 'block_size') if k in op.node_def.attr}
            print(op.type, op.name, attrs)

    def assign_to(var_name):
        ops = [op for op in graph.get_operations() if op.type == 'Assign' and op.inputs[0].op.name == var_name
               and not op.name.startswith(var_name + '/')]
        if len(ops) != 1:
            raise RuntimeError(f'Cannot identify the update op of {var_name}: {[o.name for o in ops]}')
        return ops[0]

    inputs_raw = graph.get_tensor_by_name('inputs_raw:0')
    outputs = assign_to('pre_gen').outputs[0]      # generator output written to pre_gen
    before_ops = assign_to('pre_warp')              # flow estimation + warp of the previous output
    inits = [graph.get_operation_by_name(f'{v}/Assign') for v in ('pre_inputs', 'pre_gen', 'pre_warp')]
    h, w = inputs_raw.shape[1], inputs_raw.shape[2]

    cap = cv2.VideoCapture(args.video)
    lr = []
    while len(lr) < args.frames:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.resize(frame, (frame.shape[1] // 4, frame.shape[0] // 4), interpolation=cv2.INTER_AREA)
        y0, x0 = (small.shape[0] - h) // 2, (small.shape[1] - w) // 2
        lr.append(np.ascontiguousarray(small[y0:y0 + h, x0:x0 + w]))
    stream = lr[5:0:-1] + lr                        # official hard-coded warm-up padding
    results = []
    with tf.compat.v1.Session(graph=graph) as sess:
        sess.run(inits)
        saver.restore(sess, args.checkpoint)
        for i, frame in enumerate(stream):
            feed = {inputs_raw: (frame[..., ::-1].astype(np.float32) / 255.0)[None]}
            if i != 0:
                sess.run(before_ops, feed_dict=feed)
            results.append(sess.run(outputs, feed_dict=feed)[0])
    np.savez(args.reference, lr_bgr=np.stack(lr), tf_outputs=np.stack(results), warmup=5)
    print(f'reference: {len(lr)} LR frames {h}x{w}, {len(results)} TF outputs (first 5 are warm-up)')


if __name__ == '__main__':
    main()
