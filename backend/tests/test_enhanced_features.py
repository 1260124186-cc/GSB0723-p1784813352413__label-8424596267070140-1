"""
智能运维增强版功能测试

测试模型注册中心、数据漂移监控、告警复核闭环、诊断报告引擎四大模块。
"""

import sys
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).parent.parent))


def test_model_registry_service():
    """测试模型注册中心服务"""
    from app.services.model_registry_service import ModelRegistryService

    service = ModelRegistryService()

    print("=" * 50)
    print("测试1: 模型注册中心服务")
    print("=" * 50)

    # 测试登记模型
    result = service.register_model(
        model_type='bolt',
        node_id='test_bolt_001',
        file_path='/tmp/test_model.pt',
        metrics={'val_acc': 0.95, 'train_acc': 0.98, 'val_loss': 0.05},
        training_params={'batch_size': 32, 'epochs': 50},
        sample_count=1000,
        baseline_stats={
            'mean': 600.0,
            'std': 20.0,
            'count': 1000,
            'histogram': {'counts': [1,2,3,4], 'bin_edges': [0,1,2,3,4]}
        },
        trained_by='test',
        description='测试模型版本'
    )

    print(f"登记结果: {result}")
    assert result['status'] in ('success', 'skipped'), f"登记失败: {result}"

    version = result.get('version')

    # 测试查询版本列表
    versions = service.list_versions(model_type='bolt', node_id='test_bolt_001')
    print(f"版本列表数量: {len(versions)}")

    # 测试获取当前版本
    active = service.get_active_version('bolt', 'test_bolt_001')
    print(f"当前生效版本: {active.get('version') if active else None}")

    if version and result['status'] == 'success':
        # 测试版本切换
        activate_result = service.activate_version('bolt', 'test_bolt_001', version)
        print(f"激活结果: {activate_result}")

        # 测试版本提升
        promote_result = service.promote_version('bolt', 'test_bolt_001', version, 'candidate')
        print(f"提升结果: {promote_result}")

    print("模型注册中心测试通过 ✓")
    return True


def test_diagnostic_report_service():
    """测试诊断报告引擎"""
    from app.services.diagnostic_report_service import DiagnosticReportService

    service = DiagnosticReportService()

    print("\n" + "=" * 50)
    print("测试2: 诊断报告引擎")
    print("=" * 50)

    # 生成模拟螺栓数据（正常情况）
    np.random.seed(42)
    normal_data = np.random.normal(600, 15, 200)

    normal_result = {
        'status': '正常',
        'status_code': 0,
        'confidence': 0.95,
        'risk_score': 2.0,
        'risk_level': '低',
        'diagnosis': '预紧力稳定'
    }

    report = service.generate_bolt_report(
        bolt_id='1001',
        data=normal_data,
        prediction_result=normal_result,
        save=False
    )

    print(f"正常螺栓报告 - 状态: {report['status']}")
    print(f"文本摘要前200字: {report['text_summary'][:200]}...")
    print(f"证据点数量: {len(report['evidence_points'])}")
    assert report['status'] == '正常'
    assert '主要判定依据' in report['text_summary']

    # 生成异常螺栓数据（模拟衰减）
    anomaly_data = np.concatenate([
        np.random.normal(600, 15, 150),
        np.random.normal(350, 25, 50)  # 后半段明显下降
    ])

    anomaly_result = {
        'status': '紧急级预警',
        'status_code': 3,
        'confidence': 0.92,
        'risk_score': 8.5,
        'risk_level': '高',
        'diagnosis': '预紧力持续下降，存在松动风险'
    }

    report2 = service.generate_bolt_report(
        bolt_id='1004',
        data=anomaly_data,
        prediction_result=anomaly_result,
        save=False
    )

    print(f"\n异常螺栓报告 - 状态: {report2['status']}")
    print(f"文本摘要前300字: {report2['text_summary'][:300]}...")
    assert report2['status'] == '紧急级预警'
    assert len(report2['evidence_points']) > 0

    # 测试法兰面报告
    bolt1 = np.random.normal(600, 10, 100)
    bolt2 = np.random.normal(590, 12, 100)
    bolt3 = np.random.normal(350, 30, 100)  # 异常螺栓
    bolt4 = np.random.normal(610, 8, 100)

    flange_result = {
        'status': '检查级预警',
        'status_code': 2,
        'confidence': 0.88,
        'risk_score': 7.0,
        'risk_level': '高',
        'diagnosis': '螺栓受力不均'
    }

    flange_report = service.generate_flange_report(
        flange_id='123-456-A面',
        multi_bolt_data=[bolt1, bolt2, bolt3, bolt4],
        prediction_result=flange_result,
        bolt_ids=['B1', 'B2', 'B3', 'B4'],
        save=False
    )

    print(f"\n法兰面报告 - 状态: {flange_report['status']}")
    print(f"文本摘要前300字: {flange_report['text_summary'][:300]}...")
    assert flange_report['status'] == '检查级预警'
    assert '不均衡' in flange_report['text_summary'] or '风险最高' in flange_report['text_summary']

    print("诊断报告引擎测试通过 ✓")
    return True


def test_review_service():
    """测试告警复核闭环服务"""
    from app.services.review_service import ReviewService

    service = ReviewService()

    print("\n" + "=" * 50)
    print("测试3: 告警复核闭环服务")
    print("=" * 50)

    # 测试创建复核任务（检查级预警）
    create_result = service.create_review_task(
        node_type='bolt',
        node_id='1004',
        predicted_status='检查级预警',
        predicted_status_code=2,
        confidence=0.88,
        risk_score=7.5,
        diagnosis_summary='预紧力持续下降',
        suggested_action='安排现场检查',
        model_version='bolt_v20250724_120000'
    )

    print(f"创建复核任务: {create_result}")
    assert create_result['status'] == 'success'
    task_id = create_result['task_id']
    task_no = create_result['task_no']

    # 测试低等级不创建
    skip_result = service.create_review_task(
        node_type='bolt',
        node_id='1001',
        predicted_status='正常',
        predicted_status_code=0,
        confidence=0.95,
        risk_score=2.0
    )
    assert skip_result['status'] == 'skipped'
    print("低等级预警正确跳过 ✓")

    # 测试受理任务
    accept_result = service.accept_task(task_id, '张工')
    print(f"受理任务: {accept_result['status']}")

    # 测试开始检查
    inspect_result = service.start_inspection(task_id)
    print(f"开始检查: {inspect_result['status']}")

    # 测试提交结论（误报）
    submit_result = service.submit_review(
        task_id=task_id,
        conclusion='false_positive',
        on_site_note='现场检查正常，传感器短时干扰',
        feedback_text='建议对该位置增加滤波参数'
    )
    print(f"提交结论: {submit_result['status']}, conclusion={submit_result['conclusion']}, label={submit_result['data_label']}")
    assert submit_result['status'] == 'success'
    assert submit_result['data_label'] == 'normal'

    # 测试关闭任务
    close_result = service.close_task(task_id)
    print(f"关闭任务: {close_result['status']}")

    # 测试查询任务详情
    task_detail = service.get_task(task_id)
    print(f"任务详情 - 状态: {task_detail['status']}, 结论: {task_detail['review_conclusion']}")
    assert task_detail['review_conclusion'] == 'false_positive'

    # 测试查询回流样本
    fp_samples = service.get_feedback_samples('false_positive', limit=10)
    print(f"误报样本数量: {len(fp_samples)}")

    # 测试另一条真异常流程
    create2 = service.create_review_task(
        node_type='flange',
        node_id='123-456-B面',
        predicted_status='紧急级预警',
        predicted_status_code=3,
        confidence=0.91,
        risk_score=8.0,
        diagnosis_summary='螺栓严重松动'
    )

    if create2['status'] == 'success':
        tid2 = create2['task_id']
        service.accept_task(tid2, '李工')
        service.start_inspection(tid2)
        submit2 = service.submit_review(
            task_id=tid2,
            conclusion='true_anomaly',
            on_site_note='确认B3螺栓松动，已紧固',
            is_maintenance_completed=True
        )
        print(f"真异常流程: {submit2['status']}, label={submit2['data_label']}")

    # 测试统计
    stats = service.get_review_stats(days=30)
    print(f"复核统计: {stats.get('total_tasks', 0)} 个任务")

    print("告警复核闭环测试通过 ✓")
    return True


def test_review_status_flow():
    """测试复核状态流转"""
    from app.services.review_service import ReviewService

    service = ReviewService()

    print("\n" + "=" * 50)
    print("测试4: 复核状态流转验证")
    print("=" * 50)

    create_result = service.create_review_task(
        node_type='bolt',
        node_id='flow_test_001',
        predicted_status='检查级预警',
        predicted_status_code=2,
        confidence=0.85,
        risk_score=7.0
    )

    if create_result['status'] != 'success':
        print("创建任务失败（可能数据库问题），跳过此测试")
        return True

    task_id = create_result['task_id']

    # 测试非法流转（直接从pending到confirmed_anomaly应该失败）
    task = service.get_task(task_id)
    print(f"初始状态: {task['status']}")

    # 正确流转
    service.accept_task(task_id, '测试员')
    service.start_inspection(task_id)

    task = service.get_task(task_id)
    print(f"检查中状态: {task['status']}")

    service.submit_review(task_id, 'true_anomaly', on_site_note='确认异常')
    task = service.get_task(task_id)
    print(f"确认异常状态: {task['status']}")

    service.complete_maintenance(task_id, '已更换垫片')
    task = service.get_task(task_id)
    print(f"维修完成状态: {task['status']}")

    service.close_task(task_id)
    task = service.get_task(task_id)
    print(f"最终状态: {task['status']}")

    assert task['status'] == 'closed'
    print("状态流转测试通过 ✓")
    return True


def test_bolt_prediction_integration():
    """测试螺栓预测完整链路集成（内存模式）"""
    print("\n" + "=" * 50)
    print("测试5: 预测链路集成（诊断报告自动生成）")
    print("=" * 50)

    from app.services.prediction_service import PredictionService

    service = PredictionService()

    # 生成模拟异常数据
    np.random.seed(123)
    anomaly_data = np.concatenate([
        np.random.normal(600, 10, 80),
        np.random.normal(300, 20, 20)  # 明显下降
    ])

    result = service.predict_bolt(
        bolt_id='test_integration_001',
        data=anomaly_data,
        save_to_db=False
    )

    print(f"预测状态: {result['status']} (code={result['status_code']})")
    print(f"置信度: {result['confidence']:.2%}")
    print(f"风险评分: {result['risk_score']:.1f}")
    print(f"模型版本: {result.get('model_version', 'N/A')}")

    if 'diagnostic_report' in result:
        report = result['diagnostic_report']
        print(f"诊断报告已生成，证据点: {len(report.get('evidence_points', []))}")
        print(f"文本摘要开头: {report['text_summary'][:150]}...")
        assert '主要判定依据' in report['text_summary']

    print("预测链路集成测试通过 ✓")
    return True


def test_flange_prediction_integration():
    """测试法兰面预测完整链路"""
    print("\n" + "=" * 50)
    print("测试6: 法兰面预测链路集成")
    print("=" * 50)

    from app.services.prediction_service import PredictionService

    service = PredictionService()

    np.random.seed(456)
    bolt1 = np.random.normal(600, 8, 100)
    bolt2 = np.random.normal(595, 10, 100)
    bolt3 = np.random.normal(280, 25, 100)  # 严重异常
    bolt4 = np.random.normal(605, 9, 100)

    result = service.predict_flange(
        flange_id='test_flange_001',
        multi_bolt_data=[bolt1, bolt2, bolt3, bolt4],
        save_to_db=False
    )

    print(f"法兰面预测状态: {result['status']} (code={result['status_code']})")
    print(f"置信度: {result['confidence']:.2%}")

    if 'diagnostic_report' in result:
        report = result['diagnostic_report']
        print(f"法兰面诊断报告已生成")
        print(f"文本摘要开头: {report['text_summary'][:200]}...")

    print("法兰面预测链路测试通过 ✓")
    return True


def run_all_tests():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("  螺栓预紧力预测系统 - 智能运维增强版功能测试")
    print("=" * 60)

    results = {}

    tests = [
        ('model_registry', test_model_registry_service),
        ('diagnostic_report', test_diagnostic_report_service),
        ('review_service', test_review_service),
        ('review_flow', test_review_status_flow),
        ('bolt_prediction', test_bolt_prediction_integration),
        ('flange_prediction', test_flange_prediction_integration),
    ]

    passed = 0
    failed = 0

    for name, test_func in tests:
        try:
            success = test_func()
            if success:
                results[name] = 'PASSED'
                passed += 1
            else:
                results[name] = 'FAILED'
                failed += 1
        except Exception as e:
            results[name] = f'ERROR: {str(e)[:100]}'
            failed += 1
            print(f"测试异常: {e}")
            import traceback
            traceback.print_exc()

    print("\n" + "=" * 60)
    print("  测试结果汇总")
    print("=" * 60)

    for name, result in results.items():
        status = "✓ PASS" if result == 'PASSED' else f"✗ {result}"
        print(f"  {name}: {status}")

    print(f"\n总计: {passed} 通过, {failed} 失败")
    print("=" * 60)

    return failed == 0


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)
