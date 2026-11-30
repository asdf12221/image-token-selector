from functools import partial
import sys
import run_multimodel_reordered_pre_ig as base
import run_native_pre_ig_paired as native
import run_cross_arch_pre_ig_controls as cross

name=sys.argv[sys.argv.index('--model')+1]
runner=base if name.startswith('Qwen') else cross if name.startswith('Idefics') else native
base.load,base.measure=runner.load,partial(runner.measure,post=True)
base.TASKS=('spinbench',)
base.main()
