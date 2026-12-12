# Scheduled warm-up: EventBridge Scheduler invokes the function every var.warm_up_minutes. The
# Lambda Web Adapter passes the event to POST /events, which loads the model bundle, so an idle
# demo does not make the next visitor wait for the bundle (13 s measured on 12 Dec 2026, against
# about 3 s for a warm estimate). It keeps one instance warm; simultaneous visitors can still
# start new, cold instances. Set warm_up_minutes = 0 to remove it.

resource "aws_iam_role" "scheduler" {
  count = var.warm_up_minutes > 0 ? 1 : 0
  name  = "${var.project}-scheduler"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "scheduler.amazonaws.com" }
      Action    = "sts:AssumeRole"
      Condition = { StringEquals = { "aws:SourceAccount" = data.aws_caller_identity.current.account_id } }
    }]
  })
}

resource "aws_iam_role_policy" "scheduler_invoke" {
  count = var.warm_up_minutes > 0 && length(aws_lambda_function.service) > 0 ? 1 : 0
  name  = "invoke-service"
  role  = aws_iam_role.scheduler[0].id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["lambda:InvokeFunction"]
      Resource = aws_lambda_function.service[0].arn
    }]
  })
}

resource "aws_scheduler_schedule" "warm_up" {
  count                        = var.warm_up_minutes > 0 && length(aws_lambda_function.service) > 0 ? 1 : 0
  name                         = "${var.project}-warm-up"
  schedule_expression          = "rate(${var.warm_up_minutes} minutes)"
  schedule_expression_timezone = "Europe/London"
  flexible_time_window {
    mode = "OFF"
  }
  target {
    arn      = aws_lambda_function.service[0].arn
    role_arn = aws_iam_role.scheduler[0].arn
    input    = jsonencode({ source = "warm-up" })
    retry_policy {
      maximum_retry_attempts = 0 # a missed warm-up is replaced by the next one
    }
  }
}
