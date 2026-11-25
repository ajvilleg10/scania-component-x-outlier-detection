from scania_outliers.pipelines.context import PipelineContext

class ScaniaOutlierPipeline:
    def __init__(self, config, config_path, run_id=None):
        self.ctx = PipelineContext(config, config_path, run_id)
    def dry_run(self, stage="preprocess", model=None):
        if stage != "preprocess": raise ValueError("Only development preprocessing is supported")
        self.ctx.logger.info("Development preparation: %s", self.ctx.paths.run_dir)
    def run(self, stage="preprocess", model=None):
        if stage != "preprocess" or not self.ctx.config.get("execution", {}).get("development_only"):
            raise ValueError("Only development preprocessing is supported")
        from scania_outliers.pipelines.stages import PreprocessingWindowingStage
        return PreprocessingWindowingStage(self.ctx).run()
    def close(self):
        self.ctx.close()
