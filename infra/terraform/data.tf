# Database (RDS), storage (S3), image registry (ECR) and secrets (Secrets Manager).

# --- secrets ---------------------------------------------------------------------------
resource "random_password" "db" {
  length  = 24
  special = false
}
resource "random_password" "app_key" {
  length  = 48
  special = false
}
resource "random_password" "admin" {
  length  = 14
  special = false
}
resource "random_password" "bank" {
  length  = 12
  special = false
}

resource "aws_secretsmanager_secret" "app" {
  name                    = "${var.project}/app"
  description             = "FedGuard passwords and signing key; read by the server at deploy time"
  recovery_window_in_days = 0 # deleted at once by terraform destroy, so apply works again later
}

resource "aws_secretsmanager_secret_version" "app" {
  secret_id = aws_secretsmanager_secret.app.id
  secret_string = jsonencode({
    POSTGRES_PASSWORD = random_password.db.result
    FG_SECRET_KEY     = random_password.app_key.result
    FG_ADMIN_PASSWORD = random_password.admin.result
    FG_BANK_PASSWORD  = random_password.bank.result
  })
}

# --- database ----------------------------------------------------------------------------
resource "aws_db_subnet_group" "main" {
  name       = "${var.project}-db"
  subnet_ids = aws_subnet.private[*].id
}

resource "aws_db_instance" "main" {
  identifier                 = "${var.project}-db"
  engine                     = "postgres"
  engine_version             = "16"
  instance_class             = var.db_instance_class
  allocated_storage          = 20
  storage_type               = "gp3"
  storage_encrypted          = true
  db_name                    = "fedguard"
  username                   = "fedguard"
  password                   = random_password.db.result
  db_subnet_group_name       = aws_db_subnet_group.main.name
  vpc_security_group_ids     = [aws_security_group.db.id]
  publicly_accessible        = false
  multi_az                   = false
  backup_retention_period    = 1
  skip_final_snapshot        = true # demo project: destroy removes it without a snapshot
  deletion_protection        = false
  apply_immediately          = true
  auto_minor_version_upgrade = true
}

# --- storage -----------------------------------------------------------------------------
# app/      compose files and deploy scripts (from this repo)
# data/     processed datasets and bank partitions (uploaded from your laptop)
# results/  training runs and model checkpoints (copied from the server after each run)
# public/   the Flower CA certificate, for a bank outside AWS
resource "aws_s3_bucket" "main" {
  bucket        = "${var.project}-${data.aws_caller_identity.me.account_id}-${var.region}"
  force_destroy = true # terraform destroy also empties it (your laptop keeps the originals)
}

resource "aws_s3_bucket_public_access_block" "main" {
  bucket                  = aws_s3_bucket.main.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

resource "aws_s3_bucket_server_side_encryption_configuration" "main" {
  bucket = aws_s3_bucket.main.id
  rule {
    apply_server_side_encryption_by_default { sse_algorithm = "AES256" }
  }
}

resource "aws_s3_bucket_versioning" "main" {
  bucket = aws_s3_bucket.main.id
  versioning_configuration { status = "Enabled" }
}

resource "aws_s3_bucket_lifecycle_configuration" "main" {
  bucket = aws_s3_bucket.main.id
  rule {
    id     = "old-versions"
    status = "Enabled"
    filter { prefix = "" }
    noncurrent_version_expiration { noncurrent_days = 14 }
  }
}

# compose files and scripts the server needs on first boot (GitHub Actions updates them later)
locals {
  repo_root = "${path.module}/../.."
  app_files = {
    "docker-compose.yml"            = "docker-compose.yml"
    "deploy/docker-compose.aws.yml" = "deploy/docker-compose.aws.yml"
    "deploy/deploy.sh"              = "deploy/deploy.sh"
    "deploy/train.sh"               = "deploy/train.sh"
    "deploy/make_tls_certs.sh"      = "deploy/make_tls_certs.sh"
  }
}

resource "aws_s3_object" "app" {
  for_each = local.app_files
  bucket   = aws_s3_bucket.main.id
  key      = "app/${each.key}"
  source   = "${local.repo_root}/${each.value}"
  etag     = filemd5("${local.repo_root}/${each.value}")
}

# --- image registry ----------------------------------------------------------------------
resource "aws_ecr_repository" "app" {
  name                 = var.project
  image_tag_mutability = "MUTABLE"
  force_delete         = true
  image_scanning_configuration { scan_on_push = true }
}

resource "aws_ecr_lifecycle_policy" "app" {
  repository = aws_ecr_repository.app.name
  policy = jsonencode({
    rules = [{
      rulePriority = 1
      description  = "keep the last 5 images"
      selection    = { tagStatus = "any", countType = "imageCountMoreThan", countNumber = 5 }
      action       = { type = "expire" }
    }]
  })
}
