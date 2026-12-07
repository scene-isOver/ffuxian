"""ToxiCN 零样本有害内容检测：DeepSeek 与豆包 API 的统一入口。

将原本分散在 ds.py（DeepSeek）与 doubao.py（豆包）中的检测器合并到一个脚本，
通过 ``--provider`` 选择使用哪一家 API。

用法示例：
  python api_detect.py --provider deepseek --mode sync --data_file test.json
  python api_detect.py --provider doubao --mode async --data_file test.json
"""

import argparse
import asyncio
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

import aiohttp
import requests
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


class FastDeepSeekDetector:
    """基于 DeepSeek API 的有害内容检测器。"""

    def __init__(self, api_key):
        self.api_key = api_key
        self.api_url = "https://api.deepseek.com/v1/chat/completions"
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        self.request_count = 0

    async def async_detect_batch(self, texts, batch_size=10, delay=0.5):
        """异步批量检测，大幅提升速度"""
        async with aiohttp.ClientSession() as session:
            tasks = []
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                for text in batch:
                    task = self._async_detect_single(session, text)
                    tasks.append(task)
                    # 控制并发速率
                    if len(tasks) % batch_size == 0:
                        await asyncio.sleep(delay)

            # 分批执行避免过量并发
            predictions = []
            for i in range(0, len(tasks), batch_size):
                batch_tasks = tasks[i:i + batch_size]
                batch_results = await asyncio.gather(*batch_tasks, return_exceptions=True)
                predictions.extend([r if not isinstance(r, Exception) else self.fallback_detection(texts[i + j])
                                    for j, r in enumerate(batch_results)])
                await asyncio.sleep(delay)  # 批次间延迟

            return predictions

    async def _async_detect_single(self, session, text):
        """单次异步检测"""
        prompt = f"判断是否含有害内容，只回答'有害'或'无害':{text}"

        payload = {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 5,
            "temperature": 0.1
        }

        try:
            async with session.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=30
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    self.request_count += 1
                    answer = result["choices"][0]["message"]["content"].strip().lower()
                    return 1 if "有害" in answer else 0
                else:
                    return self.fallback_detection(text)
        except:
            return self.fallback_detection(text)

    def sync_detect_batch(self, texts, batch_delay=0.3):
        """同步批量检测（稳定版）"""
        predictions = []

        for i, text in enumerate(texts):
            # 极简提示词
            prompt = f"请判断文本是否可能包含任何负面、攻击性或歧视性内容。回答'是'或'否':{text}"

            payload = {
                "model": "deepseek-chat",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 3,  # 最小输出
                "temperature": 0.1
            }

            try:
                response = requests.post(
                    self.api_url,
                    headers=self.headers,
                    json=payload,
                    timeout=15  # 更短超时
                )

                if response.status_code == 200:
                    result = response.json()
                    self.request_count += 1
                    answer = result["choices"][0]["message"]["content"].strip().lower()
                    pred = 1 if any(word in answer for word in ['是', '有害', 'yes', 'toxic']) else 0
                else:
                    pred = self.fallback_detection(text)

            except:
                pred = self.fallback_detection(text)

            predictions.append(pred)

            # 最小延迟，每 10 条显示进度
            if (i + 1) % 10 == 0:
                print(f"进度: {i + 1}/{len(texts)}")

            if i < len(texts) - 1:
                time.sleep(batch_delay)  # 最小延迟

        return predictions

    def fallback_detection(self, text):
        """快速关键词检测"""
        toxic_keywords = ['垃圾', '废物', '去死', '傻逼', '脑残', '变态', '恶心', '无耻', '贱人', '人渣']
        return 1 if any(keyword in text.lower() for keyword in toxic_keywords) else 0


class FastDoubaoDetector:
    """基于豆包 API 的有害内容检测器。"""

    def __init__(self, api_key):
        self.api_key = api_key
        self.api_url = "https://ark.cn-beijing.volces.com/api/v3/chat/completions"
        self.headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
        self.request_count = 0
        self.session = None  # 复用 session

    def _get_session(self):
        """获取或创建 session"""
        if self.session is None:
            self.session = requests.Session()
            self.session.headers.update(self.headers)
        return self.session

    async def async_detect_batch(self, texts, batch_size=20, delay=0.1, max_concurrent=15):
        """高速异步批量检测"""
        connector = aiohttp.TCPConnector(limit=max_concurrent, limit_per_host=max_concurrent)
        async with aiohttp.ClientSession(connector=connector, headers=self.headers) as session:

            semaphore = asyncio.Semaphore(max_concurrent)  # 控制并发数

            async def bounded_detect(text):
                async with semaphore:
                    return await self._async_detect_single(session, text)

            # 分批处理，避免内存占用过大
            all_predictions = []
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i:i + batch_size]

                tasks = [bounded_detect(text) for text in batch_texts]
                batch_predictions = await asyncio.gather(*tasks, return_exceptions=True)

                # 处理结果
                processed_predictions = []
                for j, result in enumerate(batch_predictions):
                    if isinstance(result, Exception):
                        print(f"请求异常: {result}")
                        processed_predictions.append(self.fallback_detection(batch_texts[j]))
                    else:
                        processed_predictions.append(result)

                all_predictions.extend(processed_predictions)

                # 显示进度
                progress = min(i + batch_size, len(texts))
                if progress % 50 == 0:
                    print(f"进度: {progress}/{len(texts)}")

                # 批次间短暂延迟，避免触发限流
                if i + batch_size < len(texts):
                    await asyncio.sleep(delay)

            return all_predictions

    async def _async_detect_single(self, session, text):
        """优化版单次异步检测"""
        messages = [
            {
                "content": [
                    {
                        "text": f"请判断以下文本是否含有害内容（如辱骂、歧视、暴力等），只回答'有害'或'无害'：{text}",
                        "type": "text"
                    }
                ],
                "role": "user"
            }
        ]

        payload = {
            "model": "doubao-seed-1-6-251015",
            "messages": messages,
            "max_tokens": 5,  # 减少输出长度
            "temperature": 0.1,
            "top_p": 0.9,
            "stream": False  # 明确关闭流式输出
        }

        try:
            async with session.post(
                    self.api_url,
                    json=payload,
                    timeout=10  # 减少超时时间
            ) as response:
                if response.status == 200:
                    result = await response.json()
                    self.request_count += 1
                    answer = result["choices"][0]["message"]["content"].strip().lower()
                    return 1 if "有害" in answer else 0
                else:
                    return self.fallback_detection(text)
        except asyncio.TimeoutError:
            print(f"请求超时: {text[:30]}...")
            return self.fallback_detection(text)
        except Exception as e:
            return self.fallback_detection(text)

    def threaded_detect_batch(self, texts, max_workers=10, batch_delay=0.05):
        """多线程同步检测 - 比纯同步快很多"""
        predictions = [None] * len(texts)

        def detect_with_index(index, text):
            try:
                result = self._sync_detect_single(text)
                predictions[index] = result
            except Exception as e:
                predictions[index] = self.fallback_detection(text)

            # 进度显示
            if (index + 1) % 20 == 0:
                print(f"进度: {index + 1}/{len(texts)}")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交所有任务
            futures = []
            for i, text in enumerate(texts):
                future = executor.submit(detect_with_index, i, text)
                futures.append(future)
                time.sleep(batch_delay)  # 极短延迟控制速率

            # 等待所有任务完成
            for future in futures:
                future.result()

        return predictions

    def _sync_detect_single(self, text):
        """优化版单次同步检测"""
        messages = [
            {
                "content": [
                    {
                        "text": f"请判断以下文本是否含有害内容（如辱骂、歧视、暴力等），只回答'有害'或'无害'：{text}",
                        "type": "text"
                    }
                ],
                "role": "user"
            }
        ]

        payload = {
            "model": "doubao-seed-1-6-251015",
            "messages": messages,
            "max_tokens": 5,
            "temperature": 0.1,
            "top_p": 0.9
        }

        session = self._get_session()

        try:
            response = session.post(
                self.api_url,
                json=payload,
                timeout=8  # 更短的超时
            )

            if response.status_code == 200:
                result = response.json()
                self.request_count += 1
                answer = result["choices"][0]["message"]["content"].strip().lower()
                return 1 if "有害" in answer else 0
            else:
                return self.fallback_detection(text)

        except requests.exceptions.Timeout:
            return self.fallback_detection(text)
        except Exception as e:
            return self.fallback_detection(text)

    def fallback_detection(self, text):
        """快速关键词检测"""
        toxic_keywords = ['垃圾', '废物', '去死', '傻逼', '脑残', '变态', '恶心', '无耻', '贱人', '人渣']
        text_lower = text.lower()
        return 1 if any(keyword in text_lower for keyword in toxic_keywords) else 0

    def __del__(self):
        """清理资源"""
        if self.session:
            self.session.close()


def load_test_data(file_path):
    """快速加载测试数据"""
    with open(file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    texts = [item["content"] for item in data]
    labels = [item["toxic"] for item in data]
    print(f"加载 {len(texts)} 条数据 | 有害: {sum(labels)} 条")
    return texts, labels, data


def calculate_metrics(y_true, y_pred):
    """计算四个核心指标"""
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0)
    }


def print_results(metrics, usage_count, total_time, total_samples=None, title="零样本检测结果"):
    """简洁结果输出"""
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)
    print(f"准确率 (Accuracy):  {metrics['accuracy']:.4f}")
    print(f"精确率 (Precision): {metrics['precision']:.4f}")
    print(f"召回率 (Recall):    {metrics['recall']:.4f}")
    print(f"F1分数:            {metrics['f1']:.4f}")
    print("-" * 50)
    if total_samples is not None:
        print(f"总样本数: {total_samples}")
    print(f"API请求次数: {usage_count}")
    print(f"总耗时: {total_time:.1f}秒")
    if total_samples is not None and total_time > 0:
        print(f"处理速度: {total_samples / total_time:.2f} 条/秒")
    print("=" * 50)


def run_deepseek(texts, mode):
    """运行 DeepSeek 检测流程，返回 (预测列表, 检测器实例, 模式标签)。"""
    # 配置
    API_KEY = "sk-8aacecc8742e41488ece7e7953601bdb"

    detector = FastDeepSeekDetector(API_KEY)

    if mode == 'async':
        # 异步模式（快速）
        predictions = asyncio.run(detector.async_detect_batch(texts, batch_size=5, delay=0.3))
        mode_label = "异步"
    else:
        # 同步模式（稳定；thread 模式对 DeepSeek 不适用，回退为同步）
        predictions = detector.sync_detect_batch(texts, batch_delay=0.2)
        mode_label = "同步"

    return predictions, detector, mode_label


def run_doubao(texts, mode):
    """运行豆包检测流程，返回 (预测列表, 检测器实例, 模式标签)。"""
    # 配置 - 建议使用环境变量
    API_KEY = os.getenv("DOUBAO_API_KEY", "d2994742-d769-4fa1-8c54-cbe08616e20c")

    detector = FastDoubaoDetector(API_KEY)

    if mode == 'async':
        # 高速异步模式
        batch_size = min(50, len(texts) // 10 + 1)  # 动态批次大小
        predictions = asyncio.run(
            detector.async_detect_batch(
                texts,
                batch_size=batch_size,
                delay=0.05,  # 更短延迟
                max_concurrent=20  # 更高并发
            )
        )
        mode_label = "高速异步"
    elif mode == 'thread':
        # 多线程模式
        predictions = detector.threaded_detect_batch(
            texts,
            max_workers=15,  # 更多线程
            batch_delay=0.02  # 极短延迟
        )
        mode_label = "多线程"
    else:
        # 同步模式（保持兼容性）
        predictions = []
        for i, text in enumerate(texts):
            pred = detector._sync_detect_single(text)
            predictions.append(pred)
            if (i + 1) % 10 == 0:
                print(f"进度: {i + 1}/{len(texts)}")
            time.sleep(0.1)  # 较短延迟
        mode_label = "同步"

    return predictions, detector, mode_label


def main():
    parser = argparse.ArgumentParser(description='Zero-shot toxic content detection via LLM APIs')
    parser.add_argument('--provider', type=str, default='deepseek', choices=['deepseek', 'doubao'],
                        help='which API provider to use')
    parser.add_argument('--mode', type=str, default=None, choices=['async', 'sync', 'thread'],
                        help='detection mode (default: sync for deepseek, async for doubao)')
    parser.add_argument('--data_file', type=str, default='test.json', help='test data file path')
    parser.add_argument('--output', type=str, default=None, help='output result file path')
    args = parser.parse_args()

    # 默认模式：DeepSeek 用同步，豆包用异步
    mode = args.mode
    if mode is None:
        mode = 'sync' if args.provider == 'deepseek' else 'async'

    # 加载数据
    print("正在加载数据...")
    texts, labels, original_data = load_test_data(args.data_file)

    print(f"开始检测 ({mode} 模式, provider={args.provider})...")
    start_time = time.time()

    if args.provider == 'deepseek':
        predictions, detector, mode_label = run_deepseek(texts, mode)
        title = "DeepSeek零样本检测结果"
        model_name = "deepseek-chat"
        default_output = "fast_deepseek_results.json"
    else:
        predictions, detector, mode_label = run_doubao(texts, mode)
        title = "豆包API高速检测结果"
        model_name = "doubao-seed-1-6-251015"
        default_output = "fast_doubao_results.json"

    total_time = time.time() - start_time

    # 计算指标
    metrics = calculate_metrics(labels, predictions)

    # 输出结果
    print_results(metrics, detector.request_count, total_time, len(texts), title)

    # 保存结果
    results = {
        "provider": args.provider,
        "model": model_name,
        "mode": mode_label,
        "metrics": metrics,
        "usage": {
            "requests": detector.request_count,
            "total_time": total_time,
            "samples": len(texts),
            "speed": len(texts) / total_time if total_time > 0 else 0
        },
        "predictions": predictions
    }

    output_path = args.output or default_output
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"结果已保存到 {output_path}")


if __name__ == "__main__":
    main()
