#!/usr/bin/env python3
"""
使用YOLO模型进行NSFW检测的命令行界面。
支持分类和分割模型。
"""

import argparse
import os
import pathlib
import sys
import time

import cv2
from PIL import Image
from pillow_heif import register_heif_opener
from tqdm import tqdm
from ultralytics import YOLO
from ultralytics.utils.plotting import Annotator, colors

# 启用对HEIC图像的支持
register_heif_opener()

CLASSIFICATION_MODEL_PATH = pathlib.Path(__file__).parent.parent / 'models' / 'classification_model.pt'
SEGMENTATION_MODEL_PATH = pathlib.Path(__file__).parent.parent / 'models' / 'segmentation_model.pt'

# 支持的文件扩展名
IMAGE_EXTENSIONS = ('.bmp', '.dng', '.jpg', '.jpeg', '.mpo', '.png', '.tif', '.tiff', '.webp', '.pfm', '.heic')
VIDEO_EXTENSIONS = ('.asf', '.avi', '.gif', '.m4v', '.mkv', '.mov', '.mp4', '.mpeg', '.mpg', '.ts', '.wmv', '.webm')


def load_models(classification_model_path=CLASSIFICATION_MODEL_PATH,
                segmentation_model_path=SEGMENTATION_MODEL_PATH):
    """加载分类和分割模型。"""
    classification_model = YOLO(classification_model_path)
    segmentation_model = YOLO(segmentation_model_path)
    return classification_model, segmentation_model


def classify_image(model, image_path):
    """使用分类模型对图像进行分类。"""
    image = Image.open(image_path)
    results = model(image, verbose=False)
    probs = results[0].probs

    # 获取前5个预测结果
    top5_indices = probs.top5
    top5_confidences = probs.top5conf.tolist()
    class_names = model.names

    predictions = []
    for i, idx in enumerate(top5_indices):
        predictions.append({
            'class': class_names[idx],
            'confidence': top5_confidences[i]
        })

    return predictions


def segment_image(model, image_path, conf_threshold=0.5):
    """使用分割模型识别图像中的敏感区域。"""
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法从 {image_path} 加载图像")

    results = model(image, conf=conf_threshold, agnostic_nms=True, retina_masks=True, verbose=False)
    return results


def blur_explicit_regions(image_path, segmentation_results, blur_intensity=85):
    """对分割模型检测到的敏感区域进行模糊处理。"""
    image = Image.open(image_path)
    image_with_blur = image.copy()

    boxes = segmentation_results[0].boxes.xyxy.cpu().tolist()
    clss = segmentation_results[0].boxes.cls.cpu().tolist()
    confs = segmentation_results[0].boxes.conf.cpu().tolist()

    # 对敏感区域进行模糊处理
    for box, cls, conf in zip(boxes, clss, confs):
        # 裁剪区域
        obj = image_with_blur.crop((int(box[0]), int(box[1]), int(box[2]), int(box[3])))
        # 应用高斯模糊
        from PIL import ImageFilter
        blur_obj = obj.filter(ImageFilter.GaussianBlur(radius=blur_intensity))
        # 粘贴回原图
        if blur_obj.mode == 'RGBA':
            blur_obj = blur_obj.convert('RGB')
        image_with_blur.paste(blur_obj, (int(box[0]), int(box[1])))

    return image_with_blur


def generate_output_path(input_path, output_dir=None, suffix="_anno", extension=None):
    """生成输出文件路径。
    
    Args:
        input_path: 输入文件路径
        output_dir: 输出目录路径
        suffix: 文件名后缀
        extension: 文件扩展名（如果为None，则使用原文件扩展名）
        
    Returns:
        输出文件路径
    """
    if output_dir:
        # 使用文件名而不是相对路径来避免嵌套
        filename = os.path.basename(input_path)
        # 如果指定了扩展名，则替换原扩展名
        if extension:
            filename = os.path.splitext(filename)[0] + extension
        output_path = os.path.join(output_dir, filename)
        
        # 检查是否已经包含了后缀，避免重复添加
        base_name, ext = os.path.splitext(output_path)
        if not base_name.endswith(suffix):
            final_path = f"{base_name}{suffix}{ext}"
        else:
            final_path = output_path
            
        # 确保输出目录存在
        os.makedirs(os.path.dirname(final_path), exist_ok=True)
        return final_path
    else:
        base_name, ext = os.path.splitext(input_path)
        # 如果指定了扩展名，则使用指定的扩展名
        if extension:
            ext = extension
            
        # 检查是否已经包含了后缀，避免重复添加
        if not base_name.endswith(suffix):
            final_path = f"{base_name}{suffix}{ext}"
        else:
            final_path = input_path
        return final_path


def check_file_type_and_exit(input_ext):
    """检查文件类型并在不支持时退出程序并显示错误信息。"""
    print(f"错误: 不支持的文件格式 '{input_ext}'。")
    print(f"支持的图像格式: {', '.join(IMAGE_EXTENSIONS)}")
    print(f"支持的视频格式: {', '.join(VIDEO_EXTENSIONS)}")
    sys.exit(1)


def annotate_explicit_regions(image_path, segmentation_results, output_path=None, box_line_width=2, overwrite=False, suffix="_anno"):
    """对分割模型检测到的敏感区域进行标记并保存图像。
    
    Args:
        image_path: 输入图像路径
        segmentation_results: 分割模型的结果
        output_path: 输出图像路径
        box_line_width: 标记框线宽，默认为2
        overwrite: 是否覆盖已存在的文件，默认为False
        suffix: 输出文件名后缀，默认为"_anno"
    """
    image = Image.open(image_path)
    image_with_annotations = image.copy()

    # 使用Annotator进行标记
    annotator = Annotator(image_with_annotations, line_width=box_line_width, example=segmentation_results[0].names)

    boxes = segmentation_results[0].boxes.xyxy.cpu().tolist()
    clss = segmentation_results[0].boxes.cls.cpu().tolist()
    confs = segmentation_results[0].boxes.conf.cpu().tolist()
    class_names = segmentation_results[0].names

    # 在图像上绘制边界框和标签，不同分类使用不同颜色
    for box, cls, conf in zip(boxes, clss, confs):
        class_name = class_names[int(cls)]
        label = f"{class_name} ({conf:.2f})"
        # 使用不同的颜色区分不同分类
        annotator.box_label(box, color=colors(int(cls), True), label=label)

    # 保存标记后的图像
    if output_path:
        final_output_path = output_path
        if not overwrite and os.path.exists(output_path):
            print(f"文件 {output_path} 已存在，跳过保存。")
            return annotator.im
        elif overwrite and os.path.exists(output_path):
            # 如果文件存在且允许覆盖，直接使用原路径
            final_output_path = output_path

        annotator.im.save(final_output_path)
        print(f"标记后的图像已保存至: {final_output_path}")

    return annotator.im


def process_image(classification_model, segmentation_model, image_path,
                  blur=False, annotate=False, blur_intensity=85, conf_threshold=0.5,
                  box_line_width=2, overwrite=False, suffix="_anno", output_dir=None):
    """使用分类和分割模型处理图像。"""
    print(f"正在处理图像: {image_path}")

    # 分类
    print("\n=== 分类结果 ===")
    classification_results = classify_image(classification_model, image_path)
    for i, pred in enumerate(classification_results):
        print(f"{i + 1}. {pred['class']} (置信度: {pred['confidence']:.4f})")

    # 分割
    print("\n=== 分割结果 ===")
    try:
        segmentation_results = segment_image(segmentation_model, image_path, conf_threshold)
        boxes = segmentation_results[0].boxes.xyxy.cpu().tolist()
        clss = segmentation_results[0].boxes.cls.cpu().tolist()
        confs = segmentation_results[0].boxes.conf.cpu().tolist()
        class_names = segmentation_results[0].names

        if len(boxes) > 0:
            print(f"检测到 {len(boxes)} 个敏感区域:")
            for i, (box, cls, conf) in enumerate(zip(boxes, clss, confs)):
                class_name = class_names[int(cls)]
                print(f"  {i + 1}. {class_name} (置信度: {conf:.4f})")

            # 检查blur和annotate是否同时启用
            if blur and annotate:
                print("错误: --blur 和 --annotate 参数不能同时使用。")
                return

            # 如果需要，对敏感区域进行模糊处理
            if blur:
                print(f"\n正在使用强度 {blur_intensity} 对敏感区域进行模糊处理...")
                blurred_image = blur_explicit_regions(image_path, segmentation_results, blur_intensity)

                # 保存模糊处理后的图像
                blurred_path = generate_output_path(image_path, output_dir, suffix)
                blurred_image.save(blurred_path)
                print(f"模糊处理后的图像已保存至: {blurred_path}")

            # 如果需要，对敏感区域进行标记
            elif annotate:
                print("\n正在对敏感区域进行标记...")
                annotated_path = generate_output_path(image_path, output_dir, suffix)
                annotate_explicit_regions(image_path, segmentation_results, annotated_path, box_line_width=box_line_width, overwrite=overwrite, suffix=suffix)
        else:
            print("未检测到敏感区域。")

    except Exception as e:
        print(f"分割过程中出错: {str(e)}")


def process_video(segmentation_model, video_path, output_path, blur_intensity=85, conf_threshold=0.5, suffix="_blurred"):
    """处理视频文件并对每一帧中的敏感区域进行模糊处理。"""
    print(f"正在处理视频: {video_path}")

    # 打开视频文件
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"读取视频文件时出错: {video_path}")

    # 获取视频属性
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"视频属性: {w}x{h} @ {fps}fps, {frame_count} 帧")

    # 视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

    # 逐帧处理视频
    frame_num = 0
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        # 对帧执行分割
        results = segmentation_model(frame, conf=conf_threshold, agnostic_nms=True, device='cpu', verbose=False)
        boxes = results[0].boxes.xyxy.cpu().tolist()
        clss = results[0].boxes.cls.cpu().tolist()

        if boxes is not None and len(boxes) > 0:
            annotator = Annotator(frame, line_width=2, example=results[0].names)

            for box, cls in zip(boxes, clss):
                annotator.box_label(box, color=colors(int(cls), True), label=results[0].names[int(cls)])

                # 对敏感区域进行模糊处理
                obj = frame[int(box[1]):int(box[3]), int(box[0]):int(box[2])]
                blur_obj = cv2.blur(obj, (blur_intensity, blur_intensity))
                frame[int(box[1]):int(box[3]), int(box[0]):int(box[2])] = blur_obj

        # 将处理后的帧写入输出视频
        video_writer.write(frame)

        # 进度显示
        frame_num += 1
        if frame_num % 30 == 0:  # 每30帧打印一次进度
            progress = (frame_num / frame_count) * 100
            print(f"处理中... {progress:.1f}% ({frame_num}/{frame_count} 帧)")

    # 释放视频对象
    cap.release()
    video_writer.release()
    print(f"处理后的视频已保存至: {output_path}")


def process_directory(classification_model, segmentation_model, input_dir,
                      blur=False, annotate=False, blur_intensity=85, conf_threshold=0.5,
                      box_line_width=2, overwrite=False, output_dir=None, suffix="_anno"):
    """批量处理目录中的所有支持的文件。"""
    print(f"正在批量处理目录: {input_dir}")

    # 获取所有支持的文件
    supported_files = []
    for root, dirs, files in os.walk(input_dir):
        for file in files:
            file_ext = os.path.splitext(file)[1].lower()
            if file_ext in IMAGE_EXTENSIONS or file_ext in VIDEO_EXTENSIONS:
                supported_files.append(os.path.join(root, file))

    if not supported_files:
        print("目录中没有找到支持的文件。")
        return

    print(f"找到 {len(supported_files)} 个支持的文件。")

    # 记录总耗时
    total_start_time = time.time()

    # 创建输出目录（如果指定了）
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    # 使用进度条处理文件
    for file_path in tqdm(supported_files, desc="批量处理进度"):
        file_start_time = time.time()

        try:
            file_ext = os.path.splitext(file_path)[1].lower()
            relative_path = os.path.relpath(file_path, input_dir)

            if file_ext in IMAGE_EXTENSIONS:
                # 处理图像
                print(f"\n正在处理图像: {relative_path}")
                # 如果指定了输出目录，则修改process_image函数以支持输出目录
                if output_dir:
                    # 为了支持输出目录，我们需要修改process_image函数或者在这里直接处理
                    # 这里我们选择修改调用方式，传入output_dir信息
                    process_image(
                        classification_model,
                        segmentation_model,
                        file_path,
                        blur=blur,
                        annotate=annotate,
                        blur_intensity=blur_intensity,
                        conf_threshold=conf_threshold,
                        box_line_width=box_line_width,
                        overwrite=overwrite,
                        suffix=suffix,
                        output_dir=output_dir
                    )
                else:
                    process_image(
                        classification_model,
                        segmentation_model,
                        file_path,
                        blur=blur,
                        annotate=annotate,
                        blur_intensity=blur_intensity,
                        conf_threshold=conf_threshold,
                        box_line_width=box_line_width,
                        overwrite=overwrite,
                        suffix=suffix
                    )
            elif file_ext in VIDEO_EXTENSIONS:
                # 处理视频
                print(f"\n正在处理视频: {relative_path}")
                video_output_path = generate_output_path(file_path, output_dir, suffix, ".mp4")

                process_video(
                    segmentation_model,
                    file_path,
                    video_output_path,
                    blur_intensity=blur_intensity,
                    conf_threshold=conf_threshold,
                    suffix=suffix
                )

            # 记录单个文件耗时
            file_end_time = time.time()
            file_duration = (file_end_time - file_start_time) * 1000  # 转换为毫秒
            print(f"文件 {relative_path} 处理完成，耗时: {file_duration:.2f} 毫秒")

        except Exception as e:
            print(f"处理文件 {relative_path} 时出错: {str(e)}")
            continue

    # 记录总耗时
    total_end_time = time.time()
    total_duration = (total_end_time - total_start_time) * 1000  # 转换为毫秒
    print(f"\n批量处理完成，总共处理 {len(supported_files)} 个文件，总耗时: {total_duration:.2f} 毫秒")


def main():
    parser = argparse.ArgumentParser(description="NSFW检测和标注工具",
                                     formatter_class=argparse.RawDescriptionHelpFormatter,
                                     epilog="""使用示例:
  单文件模糊处理: python predict.py image.jpg --blur --suffix _blurred
  单文件标记处理: python predict.py image.jpg --suffix _marked
  目录批量处理: python predict.py /path/to/dir --blur --suffix _result
  视频处理: python predict.py video.mp4 --output output.mp4 --suffix _processed""")

    # 输入参数
    parser.add_argument("input", help="输入文件或目录路径")

    # 核心功能参数
    parser.add_argument("-b", "--blur", action="store_true",
                        help="模糊处理敏感区域")
    parser.add_argument("-a", "--annotate", action="store_true", default=True,
                        help="标记敏感区域并保存结果图（默认启用）")

    # 通用处理参数
    parser.add_argument("-c", "--confidence", type=float, default=0.5,
                        help="检测置信度阈值 (默认: 0.5)")
    parser.add_argument("-i", "--intensity", type=int, default=85,
                        help="模糊处理强度 (默认: 85)")

    # 标记功能参数
    parser.add_argument("--box-width", type=int, default=2,
                        help="标记框线宽 (默认: 2)")
    parser.add_argument("--overwrite", action="store_true", default=False,
                        help="覆盖已存在的标记图片")
    parser.add_argument("--suffix", type=str, default="_anno",
                        help="输出文件名后缀，如 _marked (默认: _anno)")

    # 输出参数
    parser.add_argument("-o", "--output", help="输出文件路径（视频处理时必需）或批量处理输出目录")

    # 模型参数
    parser.add_argument("--classification-model", default=CLASSIFICATION_MODEL_PATH,
                        help="分类模型路径 (默认: models/classification_model.pt)")
    parser.add_argument("--segmentation-model", default=SEGMENTATION_MODEL_PATH,
                        help="分割模型路径 (默认: models/segmentation_model.pt)")

    args = parser.parse_args()

    # 检查输入路径是否存在
    if not os.path.exists(args.input):
        print(f"错误: 输入路径 '{args.input}' 不存在。")
        sys.exit(1)

    # 加载模型
    print("正在加载模型...")
    try:
        classification_model, segmentation_model = load_models(
            args.classification_model,
            args.segmentation_model
        )
        print("模型加载成功。")
    except Exception as e:
        print(f"加载模型时出错: {str(e)}")
        sys.exit(1)

    # 判断处理模式
    if os.path.isdir(args.input):
        # 批量处理目录
        process_directory(
            classification_model,
            segmentation_model,
            args.input,
            blur=args.blur,
            annotate=args.annotate,
            blur_intensity=args.intensity,
            conf_threshold=args.confidence,
            box_line_width=args.box_width,
            overwrite=args.overwrite,
            output_dir=args.output,
            suffix=args.suffix
        )
    else:
        # 处理单个文件
        input_ext = os.path.splitext(args.input)[1].lower()

        if input_ext in IMAGE_EXTENSIONS:
            # 处理图像
            process_image(
                classification_model,
                segmentation_model,
                args.input,
                blur=args.blur,
                annotate=args.annotate,
                blur_intensity=args.intensity,
                conf_threshold=args.confidence,
                box_line_width=args.box_width,
                overwrite=args.overwrite,
                suffix=args.suffix,
                output_dir=args.output
            )
        elif input_ext in VIDEO_EXTENSIONS:
            # 处理视频
            if not args.output:
                args.output = generate_output_path(args.input, None, args.suffix, ".mp4")

            try:
                process_video(
                    segmentation_model,
                    args.input,
                    args.output,
                    blur_intensity=args.intensity,
                    conf_threshold=args.confidence,
                    suffix=args.suffix
                )
            except Exception as e:
                print(f"处理视频时出错: {str(e)}")
                sys.exit(1)
        else:
            check_file_type_and_exit(input_ext)


if __name__ == "__main__":
    main()
