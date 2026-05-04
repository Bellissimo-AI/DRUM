import sys
from exps.training import BEVDepthLightningModel, parse_arguments, create_trainer
from exps.configs.drum import ckpt_path


def main():
    args = parse_arguments(sys.argv[1:])
    args_dict = vars(args).copy()
    ck = args_dict.pop('ckpt_path', None) or ckpt_path or None
    model = BEVDepthLightningModel(**args_dict)
    trainer = create_trainer(args)
    trainer.predict(model, ckpt_path=ck)


if __name__ == '__main__':
    main()
