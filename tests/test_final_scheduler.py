from code_watermarking.final_run.scheduler import Budget


def test_training_protects_calibration_and_final_reserve():
    now=[0.]
    stages={'preflight':20,'pilot':30,'main':240,'ablations':60,
            'calibration':60,'benchmark':120,'report':30}
    budget=Budget(570,stages,clock=lambda:now[0])
    budget.begin('main')
    assert budget.reserve('main')==210*60
    assert budget.allow('main',100,margin=0)
    now[0]=239*60
    assert not budget.allow('main',120,margin=0)
    assert budget.hard_remaining()>0


def test_resume_consumption_and_measured_throughput():
    now=[0.]
    budget=Budget(570,{'preflight':20,'pilot':30,'main':240,'ablations':60,
                       'calibration':60,'benchmark':120,'report':30},
                  consumed=300,clock=lambda:now[0])
    budget.begin('pilot',prior_seconds=100)
    budget.observe('rollout',24,units=3)
    assert budget.estimate('rollout',8,default=99)==64
    now[0]=10
    assert budget.elapsed()==310
    assert budget.stage_remaining('pilot')==30*60-110
