from evaluate_cellmaps_model import evaluate_model


if __name__ == "__main__":
    from argparse import Namespace

    args = Namespace(
        model_name="YOUR_MODEL_NAME",
        checkpoint_dir="YOUR_CHECKPOINT_DIR",
        sup_input_dir="/Volumes/ADATA_SE880/cellmap_data/resized_crops_vs4",
        raw_key="raw",
        label_key="label_crop/all",
        output_dir="output",

        ndim=3,
        backbone=None,  # or your backbone name
        model_type=None,  # or your model type
        out_channels=2,

        patch_shape=(400, 400, 400),  # adjust to your model
        halo_shape=(0.125, 0.125, 0.125),

        store_pred=False,
        store_img=False,
        no_export=False,
        only_export=False,
        add_boundary_transform=True,

        class_id=50,
        min_size_filter=100,
        groupings_json="/Users/o.korchevaia/Desktop/GitHub_projects/segmentation_dl/preprosessing/data/grouping_lbl.json",
        data_csv="/Users/o.korchevaia/Desktop/GitHub_projects/segmentation_dl/preprosessing/data/merged_data_div_51_42_4_43_55_50_37_49_41_w_thr.csv",
        thr=0.5,
    )

    evaluate_model(args)

