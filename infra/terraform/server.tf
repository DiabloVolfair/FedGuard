# The EC2 server that runs the whole Docker stack (API + dashboard, Caddy, Flower server,
# 5 bank containers). Managed through AWS Systems Manager: no SSH port, no key pair.

data "aws_ssm_parameter" "al2023" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

resource "aws_eip" "app" {
  domain = "vpc"
  tags   = { Name = "${var.project}-ip" }
}

locals {
  domain    = var.domain != "" ? var.domain : "${replace(aws_eip.app.public_ip, ".", "-")}.sslip.io"
  log_group = "/${var.project}/containers"
}

resource "aws_cloudwatch_log_group" "containers" {
  name              = local.log_group
  retention_in_days = 14
}

# --- permissions of the server ------------------------------------------------------------
resource "aws_iam_role" "server" {
  name = "${var.project}-server"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "ec2.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.server.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

resource "aws_iam_role_policy_attachment" "ecr_read" {
  role       = aws_iam_role.server.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryReadOnly"
}

resource "aws_iam_role_policy" "server" {
  name = "${var.project}-server"
  role = aws_iam_role.server.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:ListBucket"]
        Resource = aws_s3_bucket.main.arn
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject"]
        Resource = "${aws_s3_bucket.main.arn}/*"
      },
      {
        Effect   = "Allow"
        Action   = ["secretsmanager:GetSecretValue"]
        Resource = aws_secretsmanager_secret.app.arn
      },
      {
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"]
        Resource = "${aws_cloudwatch_log_group.containers.arn}:*"
      }
    ]
  })
}

resource "aws_iam_instance_profile" "server" {
  name = "${var.project}-server"
  role = aws_iam_role.server.name
}

# --- the server ---------------------------------------------------------------------------
resource "aws_instance" "app" {
  ami                    = data.aws_ssm_parameter.al2023.value
  instance_type          = var.instance_type
  subnet_id              = aws_subnet.public[0].id
  vpc_security_group_ids = [aws_security_group.app.id]
  iam_instance_profile   = aws_iam_instance_profile.server.name

  root_block_device {
    volume_size = var.disk_gb
    volume_type = "gp3"
    encrypted   = true
  }

  metadata_options {
    http_tokens                 = "required" # IMDSv2 only
    http_put_response_hop_limit = 2
  }

  # burstable t3/t4g types only: training is CPU-heavy, so pay a little extra instead of slowing to 30%
  dynamic "credit_specification" {
    for_each = startswith(var.instance_type, "t") ? [1] : []
    content {
      cpu_credits = "unlimited"
    }
  }

  user_data = templatefile("${path.module}/user_data.sh.tftpl", {
    bucket    = aws_s3_bucket.main.id
    region    = var.region
    secret_id = aws_secretsmanager_secret.app.arn
    ecr_repo  = aws_ecr_repository.app.repository_url
    domain    = local.domain
    db_host   = aws_db_instance.main.address
    db_user   = aws_db_instance.main.username
    db_name   = aws_db_instance.main.db_name
    log_group = local.log_group
  })

  # the server is configured on first boot; later changes arrive through deploy.sh
  lifecycle {
    ignore_changes = [ami, user_data]
  }

  depends_on = [aws_s3_object.app, aws_secretsmanager_secret_version.app]
  tags       = { Name = "${var.project}-server" }
}

resource "aws_eip_association" "app" {
  instance_id   = aws_instance.app.id
  allocation_id = aws_eip.app.id
}
