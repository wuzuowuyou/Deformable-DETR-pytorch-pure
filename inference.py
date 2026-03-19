"""
Deformable DETR 推理脚本
用法:
    python inference.py --image_path /path/to/image.jpg \
                        --checkpoint /path/to/checkpoint.pth \
                        --output_dir ./output
"""

import argparse
import torch
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from pathlib import Path
import json

from models import build_model
from util.misc import nested_tensor_from_tensor_list


# COCO类别名称
COCO_CLASSES = [
    'N/A', 'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
    'train', 'truck', 'boat', 'traffic light', 'fire hydrant', 'N/A',
    'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse',
    'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'N/A', 'backpack',
    'umbrella', 'N/A', 'N/A', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis',
    'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
    'skateboard', 'surfboard', 'tennis racket', 'bottle', 'N/A', 'wine glass',
    'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich',
    'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'N/A', 'dining table', 'N/A',
    'N/A', 'toilet', 'N/A', 'tv', 'laptop', 'mouse', 'remote', 'keyboard',
    'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'N/A',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]


def get_args_parser():
    parser = argparse.ArgumentParser('Deformable DETR 推理脚本', add_help=False)

    # 模型参数
    parser.add_argument('--lr_backbone', default=2e-5, type=float)
    parser.add_argument('--backbone', default='resnet50', type=str)
    parser.add_argument('--dilation', action='store_true')
    parser.add_argument('--position_embedding', default='sine', type=str, choices=('sine', 'learned'))
    parser.add_argument('--position_embedding_scale', default=2 * np.pi, type=float)
    parser.add_argument('--num_feature_levels', default=4, type=int)
    parser.add_argument('--enc_layers', default=6, type=int)
    parser.add_argument('--dec_layers', default=6, type=int)
    parser.add_argument('--dim_feedforward', default=1024, type=int)
    parser.add_argument('--hidden_dim', default=256, type=int)
    parser.add_argument('--dropout', default=0.1, type=float)
    parser.add_argument('--nheads', default=8, type=int)
    parser.add_argument('--num_queries', default=300, type=int)
    parser.add_argument('--dec_n_points', default=4, type=int)
    parser.add_argument('--enc_n_points', default=4, type=int)

    # 变体参数
    parser.add_argument('--with_box_refine', default=False, action='store_true')
    parser.add_argument('--two_stage', default=False, action='store_true')

    # 数据集参数
    parser.add_argument('--num_classes', default=91, type=int)
    parser.add_argument('--device', default='cuda', help='推理设备')

    # 推理参数
    parser.add_argument('--image_path', required=True, type=str, help='输入图像路径')
    parser.add_argument('--checkpoint', required=True, type=str, help='模型checkpoint路径')
    parser.add_argument('--output_dir', default='./output', type=str, help='输出目录')
    parser.add_argument('--threshold', default=0.5, type=float, help='置信度阈值')
    parser.add_argument('--save_json', action='store_true', help='保存JSON格式的检测结果')

    return parser


def box_cxcywh_to_xyxy(x):
    """将边界框从 (cx, cy, w, h) 转换为 (x1, y1, x2, y2)"""
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def rescale_bboxes(out_bbox, size):
    """将归一化的边界框缩放到原始图像尺寸"""
    img_w, img_h = size
    b = box_cxcywh_to_xyxy(out_bbox)
    b = b * torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
    return b


def load_model(args):
    """加载模型"""
    device = torch.device(args.device)

    # 构建模型
    model, criterion, postprocessors = build_model(args)
    model.to(device)

    # 加载checkpoint
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(checkpoint['model'], strict=False)
    model.eval()

    print(f"模型加载成功: {args.checkpoint}")
    return model, device


def preprocess_image(image_path):
    """图像预处理"""
    # 加载图像
    img = Image.open(image_path).convert('RGB')
    orig_size = img.size  # (width, height)

    # 图像变换
    transform = T.Compose([
        T.Resize(800),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    img_tensor = transform(img).unsqueeze(0)

    return img, img_tensor, orig_size


@torch.no_grad()
def inference(model, image_tensor, device):
    """执行推理"""
    image_tensor = image_tensor.to(device)

    # 前向传播
    outputs = model(image_tensor)

    return outputs


def postprocess(outputs, orig_size, threshold=0.5):
    """后处理检测结果"""
    # 获取预测结果
    pred_logits = outputs['pred_logits'][0]  # [300, 92]
    pred_boxes = outputs['pred_boxes'][0]    # [300, 4]

    # 计算概率
    probas = pred_logits.softmax(-1)[:, :-1]  # [300, 91] 去掉背景类

    # 获取最大概率和对应的类别
    scores, labels = probas.max(-1)

    # 过滤低置信度的检测
    keep = scores > threshold

    scores = scores[keep]
    labels = labels[keep]
    boxes = pred_boxes[keep]

    # 缩放边界框到原始图像尺寸
    boxes = rescale_bboxes(boxes, orig_size)

    return scores, labels, boxes


def visualize_results(image, scores, labels, boxes, output_path, threshold=0.5):
    """可视化检测结果"""
    draw = ImageDraw.Draw(image)

    # 尝试加载字体
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 15)
    except:
        font = ImageFont.load_default()

    # 绘制每个检测框
    for score, label, box in zip(scores, labels, boxes):
        box = box.cpu().numpy()
        x1, y1, x2, y2 = box

        # 绘制边界框
        draw.rectangle([x1, y1, x2, y2], outline='red', width=3)

        # 绘制标签和置信度
        class_name = COCO_CLASSES[label]
        text = f'{class_name}: {score:.2f}'
        draw.text((x1, y1 - 20), text, fill='red', font=font)

    # 保存结果
    image.save(output_path)
    print(f"可视化结果已保存: {output_path}")


def save_results_json(scores, labels, boxes, output_path):
    """保存检测结果为JSON格式"""
    results = []
    for score, label, box in zip(scores, labels, boxes):
        box = box.cpu().numpy().tolist()
        results.append({
            'class': COCO_CLASSES[label.item()],
            'class_id': label.item(),
            'confidence': score.item(),
            'bbox': box  # [x1, y1, x2, y2]
        })

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"检测结果已保存: {output_path}")


def main(args):
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 加载模型
    model, device = load_model(args)

    # 预处理图像
    print(f"加载图像: {args.image_path}")
    image, image_tensor, orig_size = preprocess_image(args.image_path)

    # 推理
    print("执行推理...")
    outputs = inference(model, image_tensor, device)

    # 后处理
    print("后处理结果...")
    scores, labels, boxes = postprocess(outputs, orig_size, args.threshold)

    print(f"检测到 {len(scores)} 个目标")

    # 可视化结果
    image_name = Path(args.image_path).stem
    output_image_path = output_dir / f"{image_name}_result.jpg"
    visualize_results(image.copy(), scores, labels, boxes, output_image_path, args.threshold)

    # 保存JSON结果
    if args.save_json:
        output_json_path = output_dir / f"{image_name}_result.json"
        save_results_json(scores, labels, boxes, output_json_path)

    # 打印检测结果
    print("\n检测结果:")
    for i, (score, label, box) in enumerate(zip(scores, labels, boxes)):
        class_name = COCO_CLASSES[label]
        print(f"{i+1}. {class_name}: {score:.3f} - bbox: {box.cpu().numpy()}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Deformable DETR 推理', parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
