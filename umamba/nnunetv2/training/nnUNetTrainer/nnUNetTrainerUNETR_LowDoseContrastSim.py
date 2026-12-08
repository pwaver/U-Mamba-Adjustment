from nnunetv2.training.nnUNetTrainer.nnUNetTrainer_LowDoseContrastSim import nnUNetTrainer_LowDoseContrastSim
from nnunetv2.training.nnUNetTrainer.nnUNetTrainerUNETR import nnUNetTrainerUNETR

# At deployment:
# nnUNetv2_train DATASET_NAME_OR_ID 2d all -tr nnUNetTrainerUNETR_LowDoseContrastSim


class nnUNetTrainerUNETR_LowDoseContrastSim(nnUNetTrainer_LowDoseContrastSim, nnUNetTrainerUNETR):
    """MONAI UNETR with the 30% low-dose contrast simulation augmentation.

    Multiple inheritance keeps everything UNETR-specific (patch size padded to multiples of 16,
    lr 1e-4, AdamW, no grad scaler, no deep supervision, custom train_step) while the LowDose
    parent contributes only get_training_transforms.
    MRO: this -> LowDoseContrastSim -> UNETR -> NoDeepSupervision -> nnUNetTrainer.
    """
    pass
