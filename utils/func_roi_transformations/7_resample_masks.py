#Resample ROI masks to dwi data resolution
import os
import os.path as op
import argparse
import sys
import argparse
import re
# current_dir = os.path.dirname(os.path.abspath(__file__))
# project_dir = current_dir  # main_script.py is inside project/
# sys.path.append(project_dir)
current_dir = op.dirname(op.abspath(__file__))
root_dir = op.abspath(op.join(current_dir, "..", ".."))   # folder that CONTAINS utils
sys.path.insert(0, root_dir)
from utils.resample_file import resample_file


def main(participants_file, bids_path, func_mask):
    '''
    Example:
    python 7_resample_masks.py --participants_file ./utils/study2_subjects_updated.txt --bids_path '/Users/ldaumail3/Documents/research/ampb_mt_tractometry_analysis/ampb' --func_mask 'PT'
    '''
    for participant in participants_file:
        target_file =  op.join(bids_path, 'derivatives', 'qsiprep', participant, 'ses-concat', 'dwi', participant+'_ses-concat_acq-HCPdir99_space-ACPC_desc-brain_mask.nii.gz')
         
        # mask_name = ['lhV1', 'lhPT', 'lhSTS1', 'lhLGN', 'lhPO', 'lhFEF', 'lhPU', 'lhhIP',
        #             'rhV1', 'rhPT', 'rhSTS1', 'rhLGN', 'rhPO', 'rhFEF', 'rhPU', 'rhhIP']
        
        # for mask in mask_name:
        #     hemi  = re.sub(".*(lh|rh).*", "\\1", mask)
        #     hemi  = "L" if hemi == "lh" else "R"
        #     roi = re.sub(".*(?:lh|rh)(.*)", "\\1", mask)
        #     input_file = op.join(bids_path, 'analysis', 'julich_space-ACPC_rois', participant, 'ses-concat', 'anat', participant+'_hemi-'+hemi+'_space-ACPC_desc-'+roi+'_mask.nii.gz')
        #     output_file = op.join(bids_path, 'analysis', 'julich_space-ACPC_rois', participant, 'ses-concat', 'anat', participant+'_hemi-'+hemi+'_space-ACPC_label-'+roi+'_mask.nii.gz')
        #     resample_file(input_file, target_file, output_file, interpolator = "linear")
        
        func_mask_name = [func_mask] #, 'PT'
        for mask in func_mask_name:
            for hemi in ['L', 'R']:
                input_file = op.join(bids_path, 'analysis', 'ROIs','func_roi','functional_vol_roi', participant, participant+'_hemi-'+hemi+'_space-ACPC_label-'+mask+'_mask_dilated.nii.gz')
                output_file = op.join(bids_path, 'analysis','ROIs','func_roi','functional_vol_roi', participant, participant+'_hemi-'+hemi+'_space-ACPC_label-'+mask+'_mask_dilated.nii.gz')
                resample_file(input_file, target_file, output_file, interpolator = "linear")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resample mask to target resolution for a list of participants.")
    parser.add_argument(
        "--participants_file",
        type=str,
        required=True,
        help="Path to a text file containing participant IDs (one per line)."
    )
    parser.add_argument(
        "--bids_path",
        type=str,
        required=True,
        help="Name of the tract as written in bundle file name"
    )
    parser.add_argument(
        "--func_mask",
        type=str,
        required=True,
        help="Name of functional mask as label name"
    )
    args = parser.parse_args()

    # Read participants from file
    with open(args.participants_file, "r") as f:
        participants = [line.strip() for line in f if line.strip()]

    main(participants_file = participants, bids_path = args.bids_path, func_mask = args.func_mask)




# import nibabel as nib
# brain_mask = nib.load('/Users/ldaumail3/Documents/research/ampb_mt_tractometry_analysis/ampb/derivatives/qsiprep/sub-EBxGxCCx1986/ses-concat/dwi/sub-EBxGxCCx1986_ses-concat_acq-HCPdir99_space-ACPC_desc-preproc_dwi.nii.gz')
# print(brain_mask.header)
# import nibabel as nib
# anat_brain_mask = nib.load('/Users/ldaumail3/Documents/research/ampb_mt_tractometry_analysis/ampb/derivatives/qsiprep/sub-EBxGxCCx1986/anat/sub-EBxGxCCx1986_space-ACPC_desc-brain_mask.nii.gz')
# print(anat_brain_mask.header)
# mt_roi = nib.load('/Users/ldaumail3/Documents/research/ampb_mt_tractometry_analysis/ampb/analysis/functional_vol_roi/sub-NSxLxPQx1973/sub-NSxLxPQx1973_hemi-L_space-ACPC_label-MT_mask_dilated.nii.gz')
# print(mt_roi.header)
# print((mt_roi.get_fdata() > 0).sum())
# pt_roi = nib.load('/Users/ldaumail3/Documents/research/ampb_mt_tractometry_analysis/ampb/analysis/julich_space-ACPC_rois/sub-NSxLxPQx1973/ses-concat/anat/sub-NSxLxPQx1973_hemi-L_space-ACPC_desc-PT_mask.nii.gz')
# print((pt_roi.get_fdata() > 0).sum())
# pt_roi = nib.load('/Users/ldaumail3/Documents/research/ampb_mt_tractometry_analysis/ampb/analysis/julich_space-ACPC_rois/sub-EBxGxCCx1986/ses-concat/anat/sub-EBxGxCCx1986_hemi-L_space-ACPC_desc-PT_mask.nii.gz')
# print((pt_roi.get_fdata() > 0).sum())